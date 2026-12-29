// Glimmer GPU operations for Blood. Links ggml-base and its CUDA kernels only.
// The server serializes calls to this one-slot device state.
#include "block_sizes.hpp"
#include <ggml.h>
#include <gguf.h>
#include <ggml-backend.h>
#include <ggml-cuda.h>
#include <ggml-alloc.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <cmath>
#include <string>
#include <algorithm>
#include <vector>
#include <array>
#include <unordered_map>
#include <numeric>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

extern "C" int gl_dense_open();
extern "C" void gl_iq3_prepare(ggml_tensor *);
extern "C" void gl_iq3_release();
extern "C" void gl_dense_report();
static ggml_backend_t gpu;
static bool use_dense=false;
static const bool debug_glimmer = std::getenv("GLIMMER_TRACE") != nullptr;
static int capacity;
static int local_base=0;
static constexpr int local_rows=8192+2048+512;
extern "C" void gl_cuda_shift(void **,int,int,int);
extern "C" void gl_cuda_masks(void *,void *,int,int,int,int);
static bool drafting;
enum DraftFast { REUSE_GRAPH=1, GROUP_KV=2, TILE_HEAD=4 };
static unsigned draft_fast=0;
static ggml_context *permanent;
static ggml_backend_buffer_t cache_buffer;
static void require(bool ok,const std::string &s) {if(!ok) throw std::runtime_error(s);}
struct Weights {
    int block_size=0;
    ggml_context *ctx=nullptr;
    ggml_backend_buffer_t buffer=nullptr;
    std::unordered_map<std::string,ggml_tensor*> names;
    void load(const char *path,const char *arch) {
        auto u=std::unique_ptr<gguf_context,decltype(&gguf_free)>(gguf_init_from_file(path,{true,&ctx}),gguf_free);
        require(u!=nullptr,"Bad GGUF header");
        auto a=gguf_find_key(u.get(),"general.architecture");
        require(a>=0 && gguf_get_kv_type(u.get(),a)==GGUF_TYPE_STRING && !strcmp(gguf_get_val_str(u.get(),a),arch),"Wrong GGUF architecture");
        if (!strcmp(arch, "dflash")) {
            auto scalar = [&](const char * key) {
                auto field = gguf_find_key(u.get(),key);
                require(field >= 0 && gguf_get_kv_type(u.get(),field) == GGUF_TYPE_UINT32,
                        std::string("Missing or malformed drafter field ") + key);
                return gguf_get_val_u32(u.get(),field);
            };
            const auto original = scalar("dflash.block_size");
            require(glimmer_width::valid(original), "DFlash2 block size must be 16, 24 or 32");
            require(scalar("dflash.selector_top_k") == glimmer_width::candidates &&
                    scalar("dflash.selector_rank") == 256 && scalar("tokenizer.ggml.mask_token_id") == 201818,
                    "Incompatible Muse-Glimmer DFlash2 metadata");
            block_size = int(original);
            if (const char * force = std::getenv("GL_BLOCK")) {
                require(!strcmp(force,"16") || !strcmp(force,"24") || !strcmp(force,"32"),
                        "GL_BLOCK must be 16, 24 or 32");
                block_size = std::atoi(force);
            }
            fprintf(stderr,"Blood CUDA: draft block %d (GGUF %u)\n",block_size,original);
        }
        int fd=open(path,O_RDONLY);
        struct stat s{};
        if(fd<0 || fstat(fd,&s)){if(fd>=0)close(fd);throw std::runtime_error("Could not read weights");}
        void *data=mmap(nullptr,s.st_size,PROT_READ,MAP_PRIVATE,fd,0);
        close(fd);
        require(data!=MAP_FAILED,"Cannot map weights");
        struct Mapping {void *ptr;size_t n;~Mapping(){munmap(ptr,n);}} mapping{data,(size_t)s.st_size};
        // Co-locate compatible projections. Each element still has its own
        // GGUF row and quantization. Views share the same physical storage.
        auto *header=ctx;
        ctx=ggml_init({4*1024*1024,nullptr,true});
        const int join=std::getenv("GL_JOIN")?std::atoi(std::getenv("GL_JOIN")):3;
        auto pair = [&](const std::string &ka,const std::string &kb) {
            auto *a=ggml_get_tensor(header,ka.c_str()), *b=ggml_get_tensor(header,kb.c_str());
            if(!a || !b || a->type!=b->type || !ggml_are_same_shape(a,b) || !ggml_is_matrix(a)) return;
            auto *base=ggml_new_tensor_2d(ctx,a->type,a->ne[0],2*a->ne[1]);
            names[ka]=ggml_view_2d(ctx,base,a->ne[0],a->ne[1],base->nb[1],0);
            names[kb]=ggml_view_2d(ctx,base,b->ne[0],b->ne[1],base->nb[1],ggml_nbytes(a));
        };
        const int layers=!strcmp(arch,"dflash")?5:52;
        // Capture consumes the same activation in all five layers. Store
        // adjacent K,V projections in up to 4096-row groups, preserving the
        // original small-matrix K reduction partition. Ordinary attention
        // addresses just its own pair. No second copy of the weights.
        if(layers==5 && (draft_fast&GROUP_KV)) {
            for(int i=0;i<layers;i+=2){
                const int count=std::min(layers-i,2)*2;
                std::string keys[4];
                bool compatible=true;
                for(int j=0;j<count;++j) {
                    keys[j]="blk."+std::to_string(i+j/2)+(j%2?".attn_v.weight":".attn_k.weight");
                    auto *w=ggml_get_tensor(header,keys[j].c_str());
                    if(!w || w->type!=GGML_TYPE_Q4_K || !ggml_is_matrix(w) ||
                       w->ne[0]!=6656 || w->ne[1]!=1024 || !ggml_is_contiguous(w))compatible=false;
                }
                if(!compatible)continue;
                auto *base=ggml_new_tensor_2d(ctx,GGML_TYPE_Q4_K,6656,1024*count);
                for(int j=0;j<count;++j)
                    names[keys[j]]=ggml_view_2d(ctx,base,6656,1024,base->nb[1],j*1024*base->nb[1]);
            }
        }
        for(int i=0;i<layers;++i){
            std::string prefix="blk."+std::to_string(i)+".";
            if(join&1) pair(prefix+"ffn_gate.weight",prefix+"ffn_up.weight");
            if((join&2) && layers==52) pair(prefix+"attn_q.weight",prefix+"attn_gate.weight");
        }
        for(auto *t=ggml_get_first_tensor(header);t;t=ggml_get_next_tensor(header,t)){
            const char *name=ggml_get_name(t);
            if(!names.count(name))names[name]=ggml_dup_tensor(ctx,t);
        }
        ggml_free(header);
        buffer=ggml_backend_alloc_ctx_tensors(ctx,gpu);
        require(buffer,"GPU weight allocation failed");
        ggml_backend_buffer_set_usage(buffer,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for(int i=0;i<gguf_get_n_tensors(u.get());++i){
            const char *name=gguf_get_tensor_name(u.get(),i);
            auto *t=names.at(name);
            size_t off=gguf_get_data_offset(u.get())+gguf_get_tensor_offset(u.get(),i);
            require(t && off<=mapping.n && ggml_nbytes(t)<=mapping.n-off,"Truncated GGUF");
            ggml_backend_tensor_set(t,(char*)data+off,0,ggml_nbytes(t));
            names[name]=t;
        }
        fprintf(stderr,"Blood CUDA: %s %zu tensors, %.2f GiB\n",arch,names.size(),ggml_backend_buffer_get_size(buffer)/1073741824.);
    }
    ggml_tensor *get(const std::string &s){auto it=names.find(s);require(it!=names.end(),"Missing "+s);return it->second;}
    void release(){names.clear();if(buffer)ggml_backend_buffer_free(buffer);if(ctx)ggml_free(ctx);ctx=nullptr;buffer=nullptr;}
} target,drafter;
static ggml_tensor *wt(const std::string &s){return target.get(s);}
static ggml_tensor *dw(const std::string &s){return drafter.get(s);}
static ggml_tensor *wt(const char *s){return target.get(s);}
static ggml_tensor *dw(const char *s){return drafter.get(s);}
static ggml_tensor *allocate_cache(int64_t x,int64_t y,int64_t z){return ggml_new_tensor_3d(permanent,GGML_TYPE_F16,x,y,z);}
extern "C" float gl_choose_confidence(const void*,const void*,uint32_t*,int,float,int);
// The selector orders nodes by cumulative probability, parent before child.
// Choose one of two graph sizes. Neither branch bypasses target verification.
struct AdaptiveVerification {
    int keep=0;
    float threshold=0.f;
    uint64_t rounds=0, trimmed=0, saved=0;
    double confidence=0.;
    void start(bool enabled, int width) {
        *this={};
        const char *v=getenv("GL_ADAPT");
        if(!enabled || !v)return;
        char *end=nullptr;
        threshold=std::strtof(v,&end);
        require(end!=v && !*end && threshold>=0.f && threshold<=1.f,
                "GL_ADAPT must be between zero and one");
        if(!threshold)return;
        keep=width>16?15:7;
        if(const char *p=getenv("GL_ADAPT_KEEP")){
            const long k=std::strtol(p,&end,10);
            require(end!=p && !*end && k>=1 && k<width,"GL_ADAPT_KEEP outside block");
            keep=int(k);
        }
        fprintf(stderr,"Blood CUDA: adaptive threshold=%.5f keep=%d\n",threshold,keep);
    }
    void report() const {
        if(rounds)fprintf(stderr,
            "Blood CUDA: adaptive decisions=%llu short=%llu full=%llu skipped_nodes=%llu mean_confidence=%.5f\n",
            (unsigned long long)rounds,(unsigned long long)trimmed,
            (unsigned long long)(rounds-trimmed),(unsigned long long)saved,confidence/rounds);
    }
    int choose(int limit,float p) {
        if(!keep || limit<=keep)return limit;
        require(std::isfinite(p),"Non-finite proposal confidence");
        ++rounds;
        confidence+=p;
        if(p<threshold){++trimmed;saved+=limit-keep;}
        if(rounds==1 || rounds%32==0)report();
        return p<threshold?keep:limit;
    }
} static adaptive;
extern "C" void gl_tree_masks(void*,void*,int,int,int,int,const uint32_t*,const uint32_t*);
extern "C" void gl_bucket_inputs(void*,void*,void*,void*,void*,int,int,int,int,int,int,
                                 const uint32_t*,const uint32_t*);
extern "C" void gl_gather_path(void**,int,int,int,const uint32_t*,int);
static float inverse_temp = 1.f;
static bool branching = true,verifying_tree=false;
static bool use_buckets = true;
static constexpr int max_nodes = glimmer_width::max_nodes;
static constexpr int max_guesses = glimmer_width::max_guesses;
static uint32_t parent_idx[max_nodes]{},node_depth[max_nodes]{};
#include "native_target.hpp"
static bool neo_prefix, neo_reject, neo_full, neo_mofa, neo_pure, neo_head;
static float neo_weights[16];
static int neo_pos=-1;
static unsigned neo_tail=0;
static long long neo_uses=0,neo_rounds=0;
static ggml_tensor *neo_gate=nullptr;
extern "C" void neo_mask(void *,void *,void *,int,int,int,int,unsigned);
extern "C" void neo_choose(void *,void *,void *,void *,int,int,uint32_t *);
#include "native_draft.hpp"

struct Work {
    ggml_gallocr_t alloc=nullptr;
    ggml_context *c=nullptr;
    ggml_cgraph *g=nullptr;
    ggml_tensor *ids,*positions,*local,*global,*state,*taps[9]{};
    ggml_tensor *absolute_slots=nullptr, *local_slots=nullptr;
    int pos=0,n=0,first_local=0,cached_base=0;
    int draft_limit=0;
    bool replay=false;
    ggml_tensor *cached_result=nullptr;
    std::vector<char> arena;
    void start(int at,int rows,int mode) {
        require(at>=0 && rows>0 && at+rows<=capacity,"KV limit exceeded");
        // The verification graph is immutable inside a window. All varying
        // positions, mask edges, token IDs and indices are device inputs.
        // Rebuild at a cache slide or shape change, even across requests.
        // Draft graphs have their own Work and are shape-stable within
        // a bucket. Selector width is checked in gl_end where it is known.
        const bool reusable = mode==1 || (mode==2 && (draft_fast&REUSE_GRAPH) && branching);
        replay=use_buckets && reusable && cached_result && cached_base==local_base &&
               rows==n && GGML_PAD(at+rows,256)==GGML_PAD(pos+n,256);
        pos=at;n=rows;
        if(replay)return;
        cached_result=nullptr;
        cached_base=local_base;
        if(!alloc) alloc=ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
        if(c) ggml_free(c);
        const int nodes=16384;
        arena.resize(ggml_tensor_overhead()*nodes+ggml_graph_overhead_custom(nodes,false));
        c=ggml_init({arena.size(),arena.data(),true});
        g=ggml_new_graph_custom(c,nodes,false);
        ids=ggml_new_tensor_1d(c,GGML_TYPE_I32,n);
        positions=ggml_new_tensor_1d(c,GGML_TYPE_I32,n);
        ggml_set_input(ids);ggml_set_input(positions);
        local=global=absolute_slots=local_slots=nullptr;
        first_local=std::max(0,pos-2047);
        // Same cache read addresses and tensor shapes for every step whose
        // exclusive end rounds up to the same 256-token tile. At the start
        // of a bucket we need 2047 prior keys plus n rows and 255 padding.
        // Keep prefill's direct cache copies and original attention views.
        if (use_buckets && (mode==1 || mode==2)) {
            require(n<=max_nodes && first_local>=local_base, "Invalid decode window");
            const int end=GGML_PAD(pos+n,256);
            const int span=GGML_PAD(2047+n+255,256);
            first_local=std::max(local_base,end-span);
            require(first_local>=0 && end-local_base<=local_rows, "Local KV bucket overflow");
            local_slots=ggml_new_tensor_1d(c,GGML_TYPE_I32,n);
            ggml_set_input(local_slots);
            if (mode==1) {
                absolute_slots=ggml_new_tensor_1d(c,GGML_TYPE_I32,n);
                ggml_set_input(absolute_slots);
            }
        }
        if (mode!=2 || local_slots) local=mask(first_local);
        if (mode!=2) global=mask(0);
    }
    ggml_tensor *mask(int base) {
        auto *t=ggml_new_tensor_2d(c,GGML_TYPE_F16,GGML_PAD(pos+n-base,256),n);
        ggml_set_input(t);return t;
    }
    void run(const uint32_t *input,ggml_tensor *result,uint32_t *output,bool is_draft=false,int limit=0){
        if(debug_glimmer) fprintf(stderr,"pos=%d base=%d n=%d mode=%s replay=%d\n",pos,local_base,n,is_draft?"draft":result?"verify":"fill",replay);
        for(int i=0;i<n;++i) require(input[i]<202048,"Invalid input token");
        if(!replay){
            if(is_draft && neo_full)ggml_build_forward_expand(g,neo_gate);
            if(result)ggml_build_forward_expand(g,result);
            require(ggml_gallocr_alloc_graph(alloc,g),"Graph scratch allocation failed");
        }
        ggml_backend_tensor_set(ids,input,0,4*n);
        if (local_slots) {
            if(!(is_draft && (neo_prefix||neo_reject)))gl_bucket_inputs(global ? global->data : nullptr, local->data, positions->data,
                absolute_slots ? absolute_slots->data : nullptr, local_slots->data,
                global ? global->ne[0] : 0, local->ne[0], pos, first_local, local_base, n,
                verifying_tree ? parent_idx : nullptr, verifying_tree ? node_depth : nullptr);
        } else {
            std::vector<int> p(n);
            std::iota(p.begin(),p.end(),pos);
            if(verifying_tree) for(int i=1;i<n;++i) p[i]=pos+node_depth[i];
            ggml_backend_tensor_set(positions,p.data(),0,4*n);
            if(verifying_tree) gl_tree_masks(global->data,local->data,global->ne[0],local->ne[0],pos,n,parent_idx,node_depth);
            else if(!is_draft){gl_cuda_masks(global->data,local->data,global->ne[0],local->ne[0],pos,n);}
        }
        if(is_draft && (neo_prefix||neo_reject)){
            unsigned bits=neo_reject && pos==neo_pos?neo_tail:0;
            neo_pos=-1;neo_uses+=!!bits;neo_rounds++;
            if(neo_rounds==64)fprintf(stderr,"DNeo memory used in %lld of 64 rounds\n",neo_uses);
            neo_mask(local->data,positions->data,neo_prefix?nullptr:local_slots->data,local->ne[0],pos,first_local,local_base,bits);
        }
        require(ggml_backend_graph_compute(gpu,g)==GGML_STATUS_SUCCESS,"GPU execution failed");
        if(is_draft && neo_full){
            neo_choose(dw("selector_predecessor.weight")->data,dw("selector_successor.weight")->data,
                       neo_gate->data,result->data,input[0],limit,output);
            for(int i=0;i<limit;i++){output[limit+i]=parent_idx[i+1]=i;node_depth[i+1]=i+1;}
            output[2*limit]=limit;return;
        }
        if(is_draft && branching) {
            uint32_t picked[3*max_guesses+1]{};
            const float confidence=gl_choose_confidence(blood_dflash2::alternatives->data,
                result->data,picked,limit,inverse_temp,adaptive.keep);
            output[2*limit]=uint32_t(adaptive.choose(limit,confidence));
            for(int i=0;i<limit;++i){
                const auto pred=picked[max_guesses+i],depth=picked[2*max_guesses+i];
                require(picked[i]<202048 && pred<=(unsigned)i && depth==node_depth[pred]+1,"invalid DFlash2 tree");
                output[i]=picked[i]; output[i+limit]=parent_idx[i+1]=pred;
                node_depth[i+1]=depth;
            }
        } else if(result) {
            ggml_backend_tensor_get(result,output,0,ggml_nbytes(result));
            if(neo_reject && verifying_tree && !is_draft){
                unsigned path=1;int cursor=0,count=1;
                for(int i=1;i<n;i++)if(parent_idx[i]==cursor && input[i]==output[cursor]){
                    cursor=i;count++;path|=1U<<i;
                }
                // gl_commit overwrites only the first count rows. Leave all other
                // rejected nodes at their original RoPE depth for one proposal.
                neo_tail=(((1U<<n)-1)&~path)>>count;
                neo_pos=pos+count;
            }
            for(int i=0;i<ggml_nelements(result);++i)
                require(output[i]<202048,is_draft?"Invalid DFlash2 proposal":"Invalid target prediction");
        }
    }
    void release(){if(c)ggml_free(c);if(alloc)ggml_gallocr_free(alloc);c=nullptr;alloc=nullptr;cached_result=nullptr;draft_limit=0;}
} decode,decode_short,fill,draftblock;
static Work *b;
static std::string error_text;
#define CATCH catch(const std::exception &ex){error_text=ex.what();return -1;}
extern "C" const char *gl_error(){return error_text.c_str();}
extern "C" int gl_open(const char *model,const char *draft,int ctx) try {
    const char *stable=getenv("GL_STABLE");
    use_buckets=!stable || strcmp(stable,"0")!=0;
    fprintf(stderr,"Blood CUDA: stationary decode views %s\n",use_buckets?"on":"off");
    if(const char *v=getenv("GL_TREE")) {
        inverse_temp=std::stof(v);
        require(std::isfinite(inverse_temp),"GL_TREE must be a finite number");
        branching = inverse_temp>=0.f;
    }
    capacity=ctx+32; drafting=*draft;
    const char *draft_opts = std::getenv("GL_DRAFT_FAST");
    draft_fast=drafting && draft_opts ? std::strtoul(draft_opts,nullptr,0) : 0;
    require(draft_fast<=7,"GL_DRAFT_FAST must be a bitmask in 0..7");
    if (draft_fast) fprintf(stderr,"Blood CUDA: DFlash2 replay=%d grouped_kv=%d tiled_head=%d\n",
        !!(draft_fast&REUSE_GRAPH),!!(draft_fast&GROUP_KV),!!(draft_fast&TILE_HEAD));
    if(drafting)fprintf(stderr,"Blood CUDA: %s selection, inverse temperature %.3f\n",
                        branching?"tree":"linear",inverse_temp);
    gpu=ggml_backend_cuda_init(0);
    require(gpu,"Cannot initialize CUDA");
    target.load(model,"muse-glimmer");
    if(drafting) drafter.load(draft,"dflash");
    neo_prefix=getenv("NEO_PREFIX")!=nullptr;
    neo_reject=getenv("NEO_REJECT")!=nullptr;
    neo_full=getenv("NEO_FULL")!=nullptr;
    neo_mofa=drafter.names.count("neo_mix");
    neo_head=drafter.names.count("neo_ab");
    neo_pure=neo_mofa && !drafter.names.count("neo_gain");
    
    require(use_buckets && branching && drafter.block_size==16,"DNeo lab requires tree b16 and buckets");
    require(!neo_full||neo_head,"full vocab requires fused weights");
    if(neo_mofa)ggml_backend_tensor_get(dw("neo_mix"),neo_weights,0,sizeof(neo_weights));
    fprintf(stderr,"DNeo prefix=%d rejection=%d MoFA=%d pure=%d fused=%d full=%d\n",neo_prefix,neo_reject,neo_mofa,neo_pure,neo_head,neo_full);
    permanent=ggml_init({2*1024*1024,nullptr,true});
    target_init(capacity);
    use_dense=drafting && gl_dense_open();
    if(use_dense){
        for(auto &entry:target.names)gl_iq3_prepare(entry.second);
        gl_dense_report();
    }
    adaptive.start(drafting && branching && inverse_temp>0.f,drafter.block_size);
    if(drafting)draft_init(capacity);
    cache_buffer=ggml_backend_alloc_ctx_tensors(permanent,gpu);
    require(cache_buffer,"Unable to allocate KV cache");
    ggml_backend_buffer_clear(cache_buffer,0);
    if (drafting)blood_dflash2::pack_shortlist();
    fprintf(stderr,"Blood CUDA: %.2f GiB KV cache\n",ggml_backend_buffer_get_size(cache_buffer)/1073741824.);
    return 0;
} CATCH
extern "C" uint32_t gl_block_size(){return drafting ? uint32_t(blood_dflash2::B) : 0u;}
extern "C" void gl_group_cleanup();
extern "C" void gl_close(){
    gl_group_cleanup();
    gl_iq3_release();
    adaptive.report();
    decode_short.release();
    decode.release();fill.release();draftblock.release();
    target.release();drafter.release();
    if(cache_buffer)ggml_backend_buffer_free(cache_buffer);
    if(permanent)ggml_free(permanent);
    if(gpu)ggml_backend_free(gpu);
    cache_buffer=nullptr;permanent=nullptr;gpu=nullptr;
}
extern "C" int gl_window(int base, int pos) try {
    neo_pos=-1;
    if (base==0) {local_base=0;return 0;}
    const int skip=base-local_base,keep=pos-base;
    require(skip>0 && keep>=2047 && keep<=skip && skip+keep<=local_rows,"Invalid local attention span");
    void *ptr[88]={};
    int count=0;
    for(int i=0;i<52;i++) if(i%4!=3){
        auto &w=glimmer_target::weights[i];
        ptr[count++]=w.keys->data;
        ptr[count++]=w.values->data;
    }
    if(drafting)for(auto &w:blood_dflash2::layers){
        ptr[count++]=w.cache_k->data;
        ptr[count++]=w.cache_v->data;
    }
    gl_cuda_shift(ptr,count,skip,keep);
    local_base=base;
    return 0;
} CATCH
extern "C" int gl_commit(uint32_t pos,const uint32_t *path,int n) try {
    require(b==&decode || b==&decode_short,"No active verification");
    require(drafting && verifying_tree && path && n>0 && n<=b->n &&
            b->n<=max_nodes && path[0]==0 && pos==uint32_t(b->pos) &&
            pos+b->n<=uint32_t(capacity), "Invalid accepted path");
    for(int i=1;i<n;i++) require(path[i]>path[i-1] && path[i]<uint32_t(b->n) && parent_idx[path[i]]==path[i-1],"Bad path edge");
    void *ptr[114];
    int count=0;
    for(auto &w:glimmer_target::weights){
        ptr[count++]=w.keys->data;
        ptr[count++]=w.values->data;
    }
    for(auto &w:blood_dflash2::layers){
        ptr[count++]=w.cache_k->data;
        ptr[count++]=w.cache_v->data;
    }
    gl_gather_path(ptr,count,pos,local_base,path,n);
    return 0;
} CATCH
static DraftOps proposal;
extern "C" int gl_begin(int pos,int n,int mode) try {
    if(mode==0)neo_pos=-1;
    if (mode==2) require(drafting && n==int(gl_block_size()),"Invalid draft input size");
    if (mode==1) require(n>=1 && n<=max_nodes && (n==1 || n<=int(gl_block_size())),
                         "Invalid target verification size");
    verifying_tree=branching && mode==1 && n>1;
    b=mode==2?&draftblock:(mode==1?&decode:&fill);
    // Retain each verification graph across switches. The KV cache and
    // mutable device inputs obey the same bucket and local-window checks.
    if(mode==1 && adaptive.keep && n==adaptive.keep+1)b=&decode_short;
    b->start(pos,n,mode);
    if(b->replay)return 0;
    if (mode==2) {
        require(drafting,"No draft weights");
        b->state=proposal.begin(b->c,b->ids,b->positions,pos,b->first_local,b->local,b->local_slots);
    } else {
        b->state=target_embed(b->c,b->ids);
    }
    return 0;
} CATCH
extern "C" int gl_layer(int op,int layer,int arg) try {
    if(op==6){neo_pos=-1;return 0;}
    if(b->replay)return 0;
    switch(op){
    case 0: b->taps[arg]=b->state; break;
    case 1:
        if(neo_mofa){
            if(layer==1)b->taps[5]=b->state;
            if(layer==6)b->taps[6]=b->state;
            if(layer==46)b->taps[7]=b->state;
            if(layer==51)b->taps[8]=b->state;
        }
        b->state=target_attn(b->c,b->g,layer,b->state,b->positions,arg?b->local:b->global,
                                 b->pos,b->n,arg,b->first_local,arg?b->local_slots:b->absolute_slots); break;
    case 2: b->state=target_ffn(b->c,layer,b->state); break;
    case 3: b->state=proposal.attn(b->c,layer,b->state,b->positions); break;
    case 4: b->state=proposal.ffn(b->c,layer,b->state); break;
    case 5: draft_capture(b->c,b->g,b->taps,b->pos,b->n,b->positions,b->local_slots); break;
    default: throw std::runtime_error("unknown Glimmer operation");
    }
    return 0;
} CATCH
extern "C" int gl_end(const uint32_t *input,uint32_t *out,int mode,int limit) try {
    ggml_tensor *picks=b->cached_result;
    if (b->replay && mode==2 && limit!=b->draft_limit) {
        // A generation cap can shrink the final tree, even within one
        // bucket. Rebuild all five layers before attaching the new head.
        // Do not reuse logits, candidates, or prior position data.
        b->cached_result=nullptr;
        b->start(b->pos,b->n,mode);
        b->state=proposal.begin(b->c,b->ids,b->positions,b->pos,b->first_local,b->local,b->local_slots);
        for(int i=0;i<blood_dflash2::L;++i){
            b->state=proposal.attn(b->c,i,b->state,b->positions);
            b->state=proposal.ffn(b->c,i,b->state);
        }
    }
    if(b->replay){b->run(input,picks,out,mode==2,limit);return 0;}
    if(mode==2) {
        picks=blood_dflash2::select_tokens(b->c,b->ids,b->state,limit);
        if(!branching) require(ggml_nelements(picks)==limit && picks->type==GGML_TYPE_I32,"Unexpected selector result");
    }
    else if(mode==1 && b->n==16) {
        namespace t=glimmer_target;
        auto *scores=ggml_mul_mat(b->c,t::lm_head,t::norm(b->c,b->state,t::lm_norm));
        static char op[]="blood_verify_pick";
        picks=ggml_custom_4d(b->c,GGML_TYPE_I32,b->n,1,1,1,&scores,1,nullptr,1,op);
    }
    else if(mode==1) picks=ggml_argmax(b->c,target_head(b->c,b->state));
    else ggml_build_forward_expand(b->g,b->state);
    b->run(input,picks,out,mode==2,limit);
    if(mode==1)b->cached_result=picks;
    if(mode==2 && branching && (draft_fast&REUSE_GRAPH)) {
        b->draft_limit=limit;
        b->cached_result=picks;
    }
    if(mode==2 && !branching) for(int i=0;i<limit;++i) out[limit+i]=i;
    return 0;
} CATCH
