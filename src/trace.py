from pathlib import Path
s=Path('../sprint4/fast/native.cpp').read_text().replace('struct Work {','''struct Work {
    ggml_tensor *raw[9]{};''').replace('case 1: b->state=', '''case 1: {
        const int idx[]={2,14,26,38,50,1,6,46,51};
        for(int j=0;j<9;j++)if(layer==idx[j]){b->raw[j]=b->state;ggml_set_output(b->state);}
    } b->state=''')
s=s.replace('    void release(){','''    void release(){''')
a='    }\n    void release()'
s=s.replace(a,'''        if(!is_draft && getenv("GL_CAPTURE")){
            static FILE *f=fopen(getenv("GL_CAPTURE"),"wb");require(f,"capture file");
            int h[]={pos,n,int(result!=nullptr),int(verifying_tree)};
            fwrite(h,4,4,f);fwrite(input,4,n,f);
            if(result){require(ggml_nelements(result)==n,"capture count");fwrite(output,4,n,f);}
            if(verifying_tree)fwrite(parent_idx,4,n,f);
            std::vector<float> vals(6656*n);std::vector<uint16_t> z(vals.size());
            for(auto *t:raw){
                require(t && t->type==GGML_TYPE_F32 && ggml_nelements(t)==vals.size(),"capture tap");
                ggml_backend_tensor_get(t,vals.data(),0,vals.size()*4);
                for(size_t u=0;u<vals.size();u++){uint32_t v;memcpy(&v,&vals[u],4);z[u]=(v+32767+((v>>16)&1))>>16;}
                require(fwrite(z.data(),2,z.size(),f)==z.size(),"short write");
            }
            fflush(f);
        }
'''+a)
assert 'short write' in s
Path('tree/native.cpp').write_text(s)
