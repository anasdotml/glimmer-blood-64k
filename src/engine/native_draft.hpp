#pragma once

// Muse Glimmer 1.5 DFlash2, single sequence. Included after wt(), dw() and
// allocate_cache(). All model and KV tensors are owned by the native runtime.
#include <algorithm>
#include <stdexcept>
#include <string>

namespace blood_dflash2 {
using T = ggml_tensor;
using C = ggml_context;
constexpr int H = 6656, L = 5, D = 128, Q = 32, KV = 8;
// Keep the complete noncausal block, including for a short final round.
static int B = 0;
constexpr int W = 2048, K = glimmer_width::candidates, R = 256, V = 202048;
constexpr int group = 16, groups = H / group;
constexpr float eps = 1.e-5f;

struct Layer {
    T *cache_k, *cache_v;
    T *attn_norm, *attn_base, *attn_proj, *q, *k, *v, *qn, *kn, *o;
    T *ffn_norm, *ffn_base, *ffn_proj, *up, *gate, *down;
};

static Layer layers[L];
static int draft_capacity;

static T * norm(C * c, T * x, T * weight) {
    return ggml_mul(c, ggml_rms_norm(c, x, eps), weight);
}

static T * rotate(C * c, T * x, T * positions) {
    return ggml_rope_ext(c, x, positions, nullptr, D, GGML_ROPE_TYPE_NEOX,
                         1048576, 500000.f, 1.f, 0.f, 1.f, 32.f, 1.f);
}

// RoPE uses absolute time. The scheduler periodically compacts the local KV
// buffer, whose slot zero then represents the absolute position local_base.
static T * cache_slots(C * c, T * positions, int pos, int n) {
    const int slot = pos - local_base;
    if (slot < 0 || slot > local_rows - n) throw std::runtime_error("DFlash2 local KV overflow");
    if (local_base == 0) return positions;
    return ggml_cast(c, ggml_arange(c, slot, slot + n, 1), GGML_TYPE_I32);
}

// Verification replaces the noise block with target K/V. A shorter commit
// needs no copy, and stale suffixes are hidden by the mask.
static void store(C * c, const Layer & l, T * x, T * positions, T * slots, T * & k, T * & v, T * joined=nullptr, int off=0) {
    const int n = x->ne[1];
    // In a proposal, each layer has distinct input. The joined K/V
    // weights still share a single activation quantization and contraction.
    if (!joined && use_dense && n==16 && l.k->view_src && l.k->view_src==l.v->view_src) {
        T * pair=ggml_view_2d(c,l.k->view_src,H,2*D*KV,l.k->nb[1],l.k->view_offs);
        joined=ggml_mul_mat(c,pair,x);
    }
    T * keys=joined ? ggml_view_3d(c,joined,D,KV,n,D*joined->nb[0],joined->nb[1],off*joined->nb[0])
                   : ggml_reshape_3d(c,ggml_mul_mat(c,l.k,x),D,KV,n);
    T * vals=joined ? ggml_view_2d(c,joined,D*KV,n,joined->nb[1],(off+D*KV)*joined->nb[0])
                   : ggml_mul_mat(c,l.v,x);
    keys = rotate(c, norm(c, keys, l.kn), positions);
    k = ggml_set_rows(c, l.cache_k, ggml_reshape_2d(c, keys, D * KV, n), slots);
    v = ggml_set_rows(c, l.cache_v, vals, slots);
}

// Noncausal inside the block. Each query still has its own left window edge.
// Only expose a tile-aligned slice of the local KV cache.
static T * window_mask(C * c, int pos, int first, int width) {
    const int prefix = pos - first;
    T * past_end = ggml_step(c, ggml_arange(c, 1 - prefix - B, width + 1 - prefix - B, 1));
    T * mask;
    if (prefix + B > W) {
        const int left = prefix + 1 - W;
        T * boundary = ggml_reshape_2d(c, ggml_arange(c, left, left + B, 1), 1, B);
        T * delta = ggml_sub(c, ggml_repeat_4d(c, boundary, width, B, 1, 1),
                              ggml_arange(c, 0, width, 1));
        mask = ggml_add(c, ggml_step(c, delta), past_end);
    } else {
        mask = ggml_repeat_4d(c, past_end, width, B, 1, 1);
    }
    // Finite F32 factor avoids 0 * -inf. Converts to -inf in the FP16 mask.
    return ggml_cast(c, ggml_scale(c, mask, -1.e9f), GGML_TYPE_F16);
}

static T * attention(C * c, const Layer & l, T * x, T * positions, T * slots, T * mask, int first_slot) {
    T * q = ggml_reshape_3d(c, ggml_mul_mat(c, l.q, x), D, Q, B);
    q = ggml_permute(c, rotate(c, norm(c, q, l.qn), positions), 0, 2, 1, 3);
    T * k, * v;
    if(neo_prefix){k=l.cache_k;v=l.cache_v;}
    else store(c, l, x, positions, slots, k, v);
    auto window = [&](T * cache) {
        return ggml_view_3d(c, cache, D, mask->ne[0], KV,
                            cache->nb[1], D * cache->nb[0], first_slot * cache->nb[1]);
    };
    T * a = ggml_flash_attn_ext(c, q, window(k), window(v), mask, 0.08838834764831845f, 0.f, 0.f);
    ggml_prec_set_acc(a, GGML_PREC_F32);
    return ggml_mul_mat(c, l.o, ggml_reshape_2d(c, a, D * Q, B));
}

// Two causal taps. One projected coefficient is shared by a group of 16
// channels. The input and output filters share the same dynamic projection.
static T * conv(C * c, T * x, T * dyn, T * base, int side) {
    if(ggml_is_contiguous(x) && ggml_is_contiguous(dyn) && ggml_is_contiguous(base)) {
        T *args[]={x,dyn,base};
        static char op[]="blood_pair_conv";
        T *out=ggml_custom_4d(c,GGML_TYPE_F32,H,B,1,1,args,3,nullptr,1,op);
        out->op_params[GGML_INTERNAL_OP_PARAMS]=side;
        return out;
    }
    auto term = [&](int tap, T * values) {
        const int off = 2 * side + tap;
        // Keep the token stride of the projection, avoiding a copy for each tap.
        T * d = ggml_view_3d(c, dyn, 1, groups, B, dyn->nb[0], dyn->nb[1], off * groups * dyn->nb[0]);
        d = ggml_repeat_4d(c, d, group, groups, B, 1);
        T * bias = ggml_view_2d(c, base, group, groups, group * base->nb[0], off * base->nb[1]);
        T * weight = ggml_reshape_2d(c, ggml_add(c, d, bias), H, B);
        return ggml_mul(c, weight, values);
    };
    T * prev = ggml_view_2d(c, x, H, B - 1, x->nb[1], 0);
    prev = ggml_pad_ext(c, prev, 0, 0, 1, 0, 0, 0, 0, 0);
    return ggml_add(c, term(0, x), term(1, prev));
}

static T * alternatives = nullptr;
static int proposal_vocab = V;
static T * proposal_rows=nullptr, *proposal_indices=nullptr;
static std::vector<int32_t> ordered_ids;

// Quantized vocabulary rows are independent. Keep their original code
// bytes and map each draft top-k ID back before applying the selector.
// All target verification paths continue to use the complete output head.
static void read_shortlist(){
    proposal_rows=proposal_indices=nullptr;
    ordered_ids.clear();
    const char *path=std::getenv("GL_DRAFT_IDS");
    if (!path)return;
    require(!std::getenv("GL_DRAFT_VOCAB"),"Choose one draft vocabulary filter");
    auto close_file=[](FILE *stream){std::fclose(stream);};
    std::unique_ptr<FILE,decltype(close_file)> f(std::fopen(path,"rb"),close_file);
    require(bool(f),"Unable to open DFlash2 shortlist");
    ordered_ids.resize(V);
    auto bytes=fread(ordered_ids.data(),1,V*sizeof(int32_t),f.get());
    require(!ferror(f.get()) && feof(f.get()) && bytes>=4096*sizeof(int32_t) &&
            !(bytes%(64*sizeof(int32_t))),"Invalid DFlash2 shortlist length");
    ordered_ids.resize(bytes/sizeof(int32_t));
    require(ordered_ids.front()>=0 && ordered_ids.back()<V &&
            std::is_sorted(ordered_ids.begin(),ordered_ids.end()) &&
            std::adjacent_find(ordered_ids.begin(),ordered_ids.end())==ordered_ids.end(),
            "DFlash2 shortlist IDs must increase in vocabulary range");
    proposal_vocab=int(ordered_ids.size());
    T *weight=wt("output.weight");
    require(ggml_is_matrix(weight) && ggml_is_contiguous(weight) &&
            weight->ne[0]==H && weight->ne[1]==V,"Unsupported output weight layout");
    proposal_rows=ggml_new_tensor_2d(permanent,weight->type,H,proposal_vocab);
    proposal_indices=ggml_new_tensor_2d(permanent,GGML_TYPE_I32,1,proposal_vocab);
}

static void pack_shortlist(){
    if(!proposal_rows)return;
    auto *weight=wt("output.weight");
    const size_t stride=weight->nb[1];
    std::vector<unsigned char> original(ggml_nbytes(weight));
    std::vector<unsigned char> packed(ggml_nbytes(proposal_rows));
    ggml_backend_tensor_get(weight,original.data(),0,original.size());
    for(size_t i=0;i<ordered_ids.size();++i)
        std::memcpy(packed.data()+i*stride,original.data()+ordered_ids[i]*stride,stride);
    ggml_backend_tensor_set(proposal_rows,packed.data(),0,packed.size());
    ggml_backend_tensor_set(proposal_indices,ordered_ids.data(),0,ggml_nbytes(proposal_indices));
    fprintf(stderr,"Blood CUDA: DFlash2 shortlist %d IDs, original %d verifier IDs, %.1f MiB packed\n",
            proposal_vocab,V,double(packed.size())/1048576.);
}
static T * select_tokens(C * c, T * ids, T * block, int limit) {
    // The hidden states need the full noncausal block. Only project the
    // requested predictions, skipping the anchor and unused trailing rows.
    if (limit < 1 || limit >= B) throw std::runtime_error("Invalid Glimmer proposal count");
    const int N = limit;
    // Including the anchor enables the verifier's specialized 16-column
    // projection. Drop its logits before top-k. The selector still sees
    // exactly N hypotheses and N corresponding gate activations.
    const bool tiled=use_dense && (draft_fast&TILE_HEAD) && N==15 && wt("output.weight")->type==GGML_TYPE_IQ3_S;
    T * rows = ggml_view_2d(c, block, H, N+tiled, block->nb[1], tiled ? 0 : block->nb[1]);
    T * all_hidden = norm(c, rows, dw("output_norm.weight"));
    T * hidden = tiled ? ggml_view_2d(c,all_hidden,H,N,all_hidden->nb[1],all_hidden->nb[1]) : all_hidden;
    // This draft GGUF specifies neither a logit scale nor a softcap. These
    // are raw draft logits, not the transformed scores of the verifier.
    // A contiguous prefix preserves token IDs. Neither predecessors
    // (including the original anchor) nor successor IDs need remapping.
    T * head=wt("output.weight");
    if (proposal_rows)head=proposal_rows;
    else if (proposal_vocab < V)
        head=ggml_view_2d(c,head,H,proposal_vocab,head->nb[1],0);
    T * projection=ggml_mul_mat(c,head,all_hidden);
    T * logits=tiled ? ggml_view_2d(c,projection,proposal_vocab,N,projection->nb[1],projection->nb[1]) : projection;
    T * gate = ggml_mul_mat(c, dw("selector_hidden.weight"), hidden);
    if(neo_head){
        T *ab=dw("neo_ab");
        auto v=[&](int j){return ggml_view_2d(c,ab,1,N,4,j*16*4);};
        gate=ggml_add(c,ggml_mul(c,gate,v(0)),v(1));
        if(neo_full){
            require(proposal_vocab==V && !proposal_rows && ggml_is_contiguous(logits),"need dense logits");
            require(dw("selector_successor.weight")->type==GGML_TYPE_BF16 && dw("selector_predecessor.weight")->type==GGML_TYPE_BF16,"bf16 head required");
            ggml_set_output(gate);neo_gate=gate;return logits;
        }
    }
    T * candidates = ggml_top_k(c, logits, K);
    T * unary = ggml_get_rows(c, ggml_reshape_3d(c, logits, 1, proposal_vocab, N), candidates);
    unary = ggml_reshape_3d(c, unary, K, 1, N);
    if (proposal_indices) {
        T *local_ids=ggml_reshape_1d(c,candidates,K*N);
        T *mapped=ggml_get_rows(c,proposal_indices,local_ids);
        if (branching)ggml_set_output(mapped);
        candidates=ggml_reshape_2d(c,mapped,K,N);
    }

    // All predecessor choices for the first prediction are the anchor.
    T * anchor = ggml_cast(c, ggml_view_1d(c, ids, 1, 0), GGML_TYPE_F32);
    anchor = ggml_cast(c, ggml_repeat_4d(c, anchor, K, 1, 1, 1), GGML_TYPE_I32);
    T * prev = N == 1 ? anchor : ggml_concat(c, anchor, ggml_view_1d(c, candidates, K * (N - 1), 0), 0);
    T * pred = ggml_get_rows(c, dw("selector_predecessor.weight"), prev);
    T * succ = ggml_get_rows(c, dw("selector_successor.weight"), ggml_reshape_1d(c, candidates, K * N));

    T * cond = ggml_mul(c, ggml_reshape_3d(c, pred, R, K, N), ggml_reshape_3d(c, gate, R, 1, N));
    T * pairs = ggml_mul_mat(c, ggml_reshape_3d(c, succ, R, K, N), cond);
    // Never use an invalid argmax rank as a gather index. CUDA clamp uses
    // fmaxf/fminf, mapping nonfinite scores to finite bounds. Every proposal
    // still has to match a separately computed, valid target token.
    T * scores = ggml_clamp(c, ggml_add(c, pairs, unary), -1.e30f, 1.e30f);

    if (branching) {
        alternatives = candidates;
        ggml_set_output(candidates);
        return scores;
    }
    // Each column represents a function from previous rank to next rank.
    // A parallel prefix scan composes them in up to five stages on CUDA.
    T * path = ggml_argmax(c, ggml_reshape_2d(c, scores, K, K * N));
    for (int jump = 1; jump < N; jump *= 2) {
        T * prefix = ggml_view_1d(c, path, K * jump, 0);
        T * from = ggml_view_2d(c, path, K, N - jump, K * path->nb[0], 0);
        T * to = ggml_view_3d(c, path, 1, K, N - jump, path->nb[0], K * path->nb[0],
                              K * jump * path->nb[0]);
        T * composed = ggml_get_rows(c, to, from);
        path = ggml_concat(c, prefix, ggml_reshape_1d(c, composed, K * (N - jump)), 0);
    }
    T * ranks = ggml_view_2d(c, path, 1, N, K * path->nb[0], 0);
    T * tokens = ggml_get_rows(c, ggml_reshape_3d(c, candidates, 1, K, N), ranks);
    return ggml_reshape_1d(c, tokens, N);
}
} // namespace blood_dflash2

void draft_init(int ctx) {
    using namespace blood_dflash2;
    if (ctx <= 0 || ctx > 1048576 + 512) throw std::runtime_error("invalid DFlash2 capacity");
    B = drafter.block_size;
    proposal_vocab = V;
    if (const char *value=std::getenv("GL_DRAFT_VOCAB")) {
        char *end=nullptr;
        long count=std::strtol(value,&end,10);
        if (end==value || *end || count<4096 || count>V || count%64)
            throw std::runtime_error("GL_DRAFT_VOCAB must be a multiple of 64 in 4096..202048");
        proposal_vocab=int(count);
        fprintf(stderr,"Blood CUDA: DFlash2 proposes from %d IDs, target verifies all %d IDs\n",proposal_vocab,V);
    }
    if (!glimmer_width::valid(B)) throw std::runtime_error("Invalid Glimmer block size");
    read_shortlist();
    draft_capacity = ctx;
    for (int i = 0; i < L; ++i) {
        auto load = [i](const char * suffix) {
            return dw(("blk." + std::to_string(i) + "." + suffix).c_str());
        };
        auto cache = []() { return allocate_cache(D * KV, local_rows, 1); };
        layers[i] = {cache(), cache(),
            load("attn_norm.weight"), load("attn_conv_base"), load("attn_conv_proj.weight"),
            load("attn_q.weight"), load("attn_k.weight"), load("attn_v.weight"),
            load("attn_q_norm.weight"), load("attn_k_norm.weight"), load("attn_output.weight"),
            load("ffn_norm.weight"), load("ffn_conv_base"), load("ffn_conv_proj.weight"),
            load("ffn_up.weight"), load("ffn_gate.weight"), load("ffn_down.weight")};
    }
}

void draft_capture(ggml_context * c, ggml_cgraph * g, ggml_tensor ** taps, int pos, int n,
                   ggml_tensor *positions, ggml_tensor *local_slots) {
    using namespace blood_dflash2;
    if (n == 0) return;
    if (pos < 0 || n < 0 || pos > draft_capacity + B - n) throw std::runtime_error("DFlash2 capture overflow");
    // Residual stream at the inputs of target layers 2, 14, 26, 38, 50.
    T *x=nullptr;
    if(!neo_pure){
        T *features=taps[0];
        for(int i=1;i<L;i++)features=ggml_concat(c,features,taps[i],0);
        x=ggml_mul_mat(c,dw("fc.weight"),features);
    }
    if(neo_mofa){
        T *mix=ggml_scale(c,taps[0],neo_weights[0]);
        for(int i=1;i<9;i++)mix=ggml_add(c,mix,ggml_scale(c,taps[i],neo_weights[i]));
        x=neo_pure ? mix : ggml_add(c,x,ggml_mul(c,ggml_rms_norm(c,mix,eps),dw("neo_gain")));
    }
    x=norm(c,x,dw("enc.output_norm.weight"));
    T * slots = local_slots;
    if (!slots) {
        slots = local_base == 0 && !verifying_tree ? positions :
            ggml_cast(c, ggml_arange(c, pos-local_base, pos-local_base+n, 1), GGML_TYPE_I32);
    }
    T * last_group=nullptr, *joined=nullptr;
    for (const Layer & l : layers) {
        T * k, * v;
        T * group_weight=(use_dense && n==16 && l.k->view_src==l.v->view_src) ? l.k->view_src : nullptr;
        if (last_group!=group_weight) {
            joined=group_weight ? ggml_mul_mat(c,group_weight,x) : nullptr;
            last_group=group_weight;
        }
        const int off=joined ? int(l.k->view_offs/l.k->nb[1]) : 0;
        store(c, l, x, positions, slots, k, v, joined, off);
        ggml_build_forward_expand(g, k);
        ggml_build_forward_expand(g, v);
    }
}

// Per-block scratch. Blood schedules each attention and FFN pair.
struct DraftOps {
    ggml_tensor *mask=nullptr, *slots=nullptr;
    int first_slot=0;
    ggml_tensor *begin(ggml_context *c,ggml_tensor *ids,ggml_tensor *positions,int pos,
                       int first,ggml_tensor *local_mask,ggml_tensor *local_slots) {
        using namespace blood_dflash2;
        if (pos < 0 || pos > draft_capacity || ggml_nelements(ids) != B || ggml_nelements(positions) != B)
            throw std::runtime_error("invalid DFlash2 noise block");
        const int width = local_mask ? local_mask->ne[0] : (pos - first + B + 255) & ~255;
        first_slot = first - local_base;
        if (first_slot < 0 || first_slot > local_rows - width)
            throw std::runtime_error("DFlash2 local attention window unavailable");
        slots = local_slots ? local_slots : cache_slots(c, positions, pos, B);
        mask = local_mask ? local_mask : window_mask(c, pos, first, width);
        return ggml_get_rows(c, wt("token_embd.weight"), ids);
    }
    ggml_tensor *attn(ggml_context *c,int i,ggml_tensor *x,ggml_tensor *positions) {
        using namespace blood_dflash2;
        const Layer &l = layers[i];
        T *y = norm(c, x, l.attn_norm);
        T *dyn = ggml_mul_mat(c, l.attn_proj, y);
        y = conv(c, y, dyn, l.attn_base, 0);
        y = attention(c, l, y, positions, slots, mask, first_slot);
        return ggml_add(c, x, conv(c, y, dyn, l.attn_base, 1));
    }
    ggml_tensor *ffn(ggml_context *c,int i,ggml_tensor *x) {
        using namespace blood_dflash2;
        const Layer &l = layers[i];
        static const bool lean=[](){
            auto s=std::getenv("GL_FAST_LEAN");
            const bool on=s && !strcmp(s,"1");
            if(on)fprintf(stderr,"Blood CUDA: lean draft skips FFN 2\n");
            return on;
        }();
        if(lean && i==2)return x;
        T *y = norm(c, x, l.ffn_norm);
        T *dyn = ggml_mul_mat(c, l.ffn_proj, y);
        y = conv(c, y, dyn, l.ffn_base, 0);
        y = l.gate->view_src ? ggml_swiglu(c,ggml_mul_mat(c,l.gate->view_src,y)) : ggml_swiglu_split(c, ggml_mul_mat(c, l.gate, y), ggml_mul_mat(c, l.up, y));
        y = ggml_mul_mat(c, l.down, y);
        return ggml_add(c, x, conv(c, y, dyn, l.ffn_base, 1));
    }
};
