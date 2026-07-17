#include "llama.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
constexpr int kBlock = 16;
constexpr int kShared = 80;

struct Config {
    std::string model;
    std::string source = "prompts/semantic_cache/prefixes/system_general.txt";
    std::string target = "prompts/semantic_cache/prefixes/tool_device_ops.txt";
    std::string query = "prompts/semantic_cache/queries/query_tool_plan.txt";
    int ngl = 99, threads = 4, n_ctx = 4096, n_batch = 1024, n_ubatch = 512;
    int n_predict = 8;
};

Config args(int argc, char** argv) {
    Config c;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto value = [&]() { if (++i >= argc) throw std::runtime_error("missing " + a); return std::string(argv[i]); };
        if (a == "--model") c.model = value();
        else if (a == "--source-file") c.source = value();
        else if (a == "--target-file") c.target = value();
        else if (a == "--query-file") c.query = value();
        else if (a == "--ngl") c.ngl = std::stoi(value());
        else if (a == "--threads") c.threads = std::stoi(value());
        else if (a == "--ctx") c.n_ctx = std::stoi(value());
        else if (a == "--batch") c.n_batch = std::stoi(value());
        else if (a == "--ubatch") c.n_ubatch = std::stoi(value());
        else if (a == "--n-predict") c.n_predict = std::stoi(value());
        else throw std::runtime_error("unknown argument: " + a);
    }
    if (c.model.empty()) throw std::runtime_error("--model is required");
    return c;
}

std::string read(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

std::vector<llama_token> tokenize(const llama_vocab* vocab, const std::string& text) {
    int n = llama_tokenize(vocab, text.data(), static_cast<int>(text.size()), nullptr, 0, false, true);
    if (n < 0) n = -n;
    std::vector<llama_token> out(n);
    n = llama_tokenize(vocab, text.data(), static_cast<int>(text.size()), out.data(), n, false, true);
    if (n <= 0) throw std::runtime_error("tokenize failed");
    out.resize(n); return out;
}

std::string piece(const llama_vocab* vocab, llama_token token) {
    std::vector<char> b(128);
    for (;;) {
        int n = llama_token_to_piece(vocab, token, b.data(), static_cast<int>(b.size()), 0, true);
        if (n >= 0) return {b.data(), static_cast<size_t>(n)};
        b.resize(-n);
    }
}

void eval(llama_context* ctx, const std::vector<llama_token>& tokens,
          int begin, int end, llama_seq_id seq, bool logits, int pos_base = -1) {
    if (begin == end) return;
    llama_batch batch = llama_batch_init(end - begin, 0, 1);
    batch.n_tokens = end - begin;
    for (int i = 0; i < batch.n_tokens; ++i) {
        batch.token[i] = tokens[begin + i];
        batch.pos[i] = pos_base >= 0 ? pos_base + i : begin + i;
        batch.n_seq_id[i] = 1; batch.seq_id[i][0] = seq; batch.logits[i] = 0;
    }
    if (logits) batch.logits[batch.n_tokens - 1] = 1;
    int rc = llama_decode(ctx, batch); llama_batch_free(batch);
    if (rc) throw std::runtime_error("llama_decode failed: " + std::to_string(rc));
}

void canonical(llama_context* ctx, const std::vector<llama_token>& tokens,
               int begin, int end, llama_seq_id seq, const std::string& label) {
    if (begin % kBlock || begin < 0 || end > static_cast<int>(tokens.size()))
        throw std::runtime_error("invalid canonical range");
    int p = begin;
    while (p + kBlock <= end) {
        std::cout << "segment path=" << label << " seq=" << seq << " range=[" << p << "," << p+kBlock << ")\n";
        eval(ctx, tokens, p, p + kBlock, seq, false); p += kBlock;
    }
    if (p < end) {
        std::cout << "segment path=" << label << " seq=" << seq << " range=[" << p << "," << end << ") remainder=1\n";
        eval(ctx, tokens, p, end, seq, false);
    }
}

struct Result {
    std::string name; bool unified = false, supported = true;
    int n_seq = 0; llama_seq_id source=-1, target=-1, worker=-1;
    bool remove_ok = false; std::vector<float> logits;
    std::vector<llama_token> generated; int top1=-1, top2=-1; float top1v=0, top2v=0;
};

using Context = std::unique_ptr<llama_context, decltype(&llama_free)>;

Context context(llama_model* model, const Config& c, bool unified, int nseq) {
    auto p = llama_context_default_params();
    p.n_ctx=c.n_ctx; p.n_batch=c.n_batch; p.n_ubatch=c.n_ubatch; p.n_seq_max=nseq;
    p.kv_unified=unified; p.n_threads=c.threads; p.n_threads_batch=c.threads;
    llama_context* raw = llama_init_from_model(model, p);
    if (!raw) throw std::runtime_error("context creation failed");
    return Context(raw, llama_free);
}

void copy(llama_context* ctx, int from, int to, int begin, int end, const std::string& path) {
    std::cout << "seq_copy path=" << path << " source=" << from << " target=" << to
              << " range=[" << begin << "," << end << ")\n";
    llama_memory_seq_cp(llama_get_memory(ctx), from, to, begin, end);
}

void positions(llama_context* ctx, const Result& r) {
    auto mem=llama_get_memory(ctx);
    if (r.source>=0) std::cout << "positions source min=" << llama_memory_seq_pos_min(mem,r.source)
                              << " max=" << llama_memory_seq_pos_max(mem,r.source) << "\n";
    if (r.target>=0) std::cout << "positions target min=" << llama_memory_seq_pos_min(mem,r.target)
                              << " max=" << llama_memory_seq_pos_max(mem,r.target) << "\n";
    if (r.worker>=0) std::cout << "positions worker min=" << llama_memory_seq_pos_min(mem,r.worker)
                              << " max=" << llama_memory_seq_pos_max(mem,r.worker) << "\n";
}

void finish(llama_context* ctx, const llama_vocab* vocab,
            const std::vector<llama_token>& prefix, const std::vector<llama_token>& query,
            llama_seq_id seq, const Config& c, Result& r) {
    std::cout << "query_start_pos=" << prefix.size() << " query_tokens=" << query.size() << " seq=" << seq << "\n";
    eval(ctx, query, 0, static_cast<int>(query.size()), seq, true,
         static_cast<int>(prefix.size()));
    llama_synchronize(ctx);
    const int nv=llama_vocab_n_tokens(vocab); const float* ptr=llama_get_logits_ith(ctx,-1);
    r.logits.assign(ptr,ptr+nv);
    std::vector<int> ids(nv); for(int i=0;i<nv;++i) ids[i]=i;
    std::partial_sort(ids.begin(),ids.begin()+2,ids.end(),[&](int a,int b){return r.logits[a]>r.logits[b];});
    r.top1=ids[0]; r.top2=ids[1]; r.top1v=r.logits[r.top1]; r.top2v=r.logits[r.top2];
    int pos=static_cast<int>(prefix.size()+query.size());
    for(int i=0;i<c.n_predict;++i) {
        const float* l=llama_get_logits_ith(ctx,-1);
        llama_token tok=static_cast<llama_token>(std::max_element(l,l+nv)-l);
        if(llama_vocab_is_eog(vocab,tok)) break;
        r.generated.push_back(tok);
        if(i+1<c.n_predict) {
            std::vector<llama_token> one{tok}; eval(ctx,one,0,1,seq,true,pos);
        }
        ++pos;
    }
    std::cout << "top1 id=" << r.top1 << " piece=[" << piece(vocab,r.top1) << "] logit=" << r.top1v << "\n"
              << "top2 id=" << r.top2 << " piece=[" << piece(vocab,r.top2) << "] logit=" << r.top2v << "\n"
              << "top1_top2_margin=" << r.top1v-r.top2v << "\nfirst_generated_token="
              << (r.generated.empty() ? -1 : r.generated[0]) << "\ngenerated_token_ids=";
    for (auto token : r.generated) {
        std::cout << token << ";";
    }
    std::cout << "\n";
}

Result run(int id, llama_model* model, const llama_vocab* vocab, const Config& c,
           const std::vector<llama_token>& source, const std::vector<llama_token>& target,
           const std::vector<llama_token>& query) {
    static const char* names[]={"R0_non_unified_direct","R1_unified_direct_empty",
      "R2_unified_direct_with_source_resident","R3_source_80_only_share",
      "R4_full_source_then_share","R5_full_source_share_then_remove_source",
      "R6_full_source_share_then_remove_source_suffix","R7_copy_before_source_suffix_append",
      "R8_promoted_target_via_worker"};
    Result r; r.name=names[id]; r.unified=id!=0; r.n_seq=id==0?1:3;
    r.source=id>=2?0:-1; r.target=id==0?0:1; r.worker=id==8?2:-1;
    auto ctx=context(model,c,r.unified,r.n_seq);
    std::cout << "\n[PATH " << r.name << "]\nkv_unified=" << r.unified << " n_seq_max=" << r.n_seq
              << " source_seq=" << r.source << " target_seq=" << r.target << " worker_seq=" << r.worker << "\n";
    if(id==0 || id==1) canonical(ctx.get(),target,0,target.size(),r.target,r.name);
    else if(id==2) { canonical(ctx.get(),source,0,source.size(),0,r.name+"_source"); canonical(ctx.get(),target,0,target.size(),1,r.name+"_target"); }
    else if(id==3) { canonical(ctx.get(),source,0,kShared,0,r.name+"_source"); copy(ctx.get(),0,1,0,kShared,r.name); canonical(ctx.get(),target,kShared,target.size(),1,r.name+"_target"); }
    else if(id>=4 && id<=6) {
        canonical(ctx.get(),source,0,source.size(),0,r.name+"_source"); copy(ctx.get(),0,1,0,kShared,r.name);
        if(id==5) { r.remove_ok=llama_memory_seq_rm(llama_get_memory(ctx.get()),0,-1,-1); std::cout<<"seq_remove full source ok="<<r.remove_ok<<"\n"; }
        if(id==6) { r.remove_ok=llama_memory_seq_rm(llama_get_memory(ctx.get()),0,kShared,-1); std::cout<<"seq_remove source suffix ok="<<r.remove_ok<<" range=[80,-1)\n"; r.supported=r.remove_ok; }
        canonical(ctx.get(),target,kShared,target.size(),1,r.name+"_target");
    } else if(id==7) {
        canonical(ctx.get(),source,0,kShared,0,r.name+"_source_head"); copy(ctx.get(),0,1,0,kShared,r.name);
        canonical(ctx.get(),source,kShared,source.size(),0,r.name+"_source_suffix");
        canonical(ctx.get(),target,kShared,target.size(),1,r.name+"_target_suffix");
    } else if(id==8) {
        canonical(ctx.get(),source,0,source.size(),0,r.name+"_source"); copy(ctx.get(),0,1,0,kShared,r.name);
        canonical(ctx.get(),target,kShared,target.size(),1,r.name+"_target");
        copy(ctx.get(),1,2,0,target.size(),r.name+"_promotion");
    }
    positions(ctx.get(),r); finish(ctx.get(),vocab,target,query,id==8?2:r.target,c,r); return r;
}

Result run_extra(int id, llama_model* model, const llama_vocab* vocab, const Config& c,
                 const std::vector<llama_token>& source,
                 const std::vector<llama_token>& target,
                 const std::vector<llama_token>& unrelated,
                 const std::vector<llama_token>& query) {
    static const char* names[] = {
        "R9_prefix_node_resident_direct",
        "R10_unrelated_full_resident_direct",
        "R11_multiple_prefix_nodes_resident",
        "R12_destructive_promotion",
        "R13_destructive_promotion_with_other_full_entry",
        "R14_repeated_destructive_promotions",
        "R14_direct_rag_reference"
    };
    const int index = id - 9;
    Result r; r.name = names[index]; r.unified = true; r.n_seq = 3;
    auto ctx = context(model, c, true, 3);
    std::cout << "\n[PATH " << r.name << "]\nkv_unified=1 n_seq_max=3\n";
    const std::vector<llama_token>* final_prefix = &target;
    llama_seq_id query_seq = 1;
    if (id == 9) {
        r.source=0; r.target=1;
        canonical(ctx.get(),source,0,kShared,0,r.name+"_source_node");
        canonical(ctx.get(),target,0,target.size(),1,r.name+"_target");
    } else if (id == 10) {
        r.source=0; r.target=1;
        canonical(ctx.get(),unrelated,0,unrelated.size(),0,r.name+"_unrelated");
        canonical(ctx.get(),target,0,target.size(),1,r.name+"_target");
    } else if (id == 11) {
        r.source=0; r.target=2;
        canonical(ctx.get(),source,0,kShared,0,r.name+"_source_node");
        canonical(ctx.get(),unrelated,0,kShared,1,r.name+"_unrelated_node");
        canonical(ctx.get(),target,0,target.size(),2,r.name+"_target");
        query_seq=2;
    } else if (id == 12) {
        r.source=0; r.target=1;
        canonical(ctx.get(),source,0,source.size(),0,r.name+"_source_full");
        copy(ctx.get(),0,1,0,kShared,r.name);
        r.remove_ok=llama_memory_seq_rm(llama_get_memory(ctx.get()),0,kShared,-1);
        r.supported=r.remove_ok;
        std::cout<<"seq_remove source suffix ok="<<r.remove_ok<<" metadata_downgrade=full_to_prefix_node\n";
        std::cout<<"source_node_after_downgrade min="<<llama_memory_seq_pos_min(llama_get_memory(ctx.get()),0)
                 <<" max="<<llama_memory_seq_pos_max(llama_get_memory(ctx.get()),0)<<"\n";
        canonical(ctx.get(),target,kShared,target.size(),1,r.name+"_target_suffix");
    } else if (id == 13) {
        r.source=1; r.target=2;
        canonical(ctx.get(),unrelated,0,unrelated.size(),0,r.name+"_unrelated_full");
        canonical(ctx.get(),source,0,source.size(),1,r.name+"_source_full");
        copy(ctx.get(),1,2,0,kShared,r.name);
        r.remove_ok=llama_memory_seq_rm(llama_get_memory(ctx.get()),1,kShared,-1);
        r.supported=r.remove_ok;
        std::cout<<"seq_remove current source suffix ok="<<r.remove_ok
                 <<" unrelated_full_resident=1\n";
        canonical(ctx.get(),target,kShared,target.size(),2,r.name+"_target_suffix");
        query_seq=2;
    } else if (id == 14) {
        r.source=1; r.target=2; final_prefix=&unrelated; query_seq=2;
        canonical(ctx.get(),source,0,source.size(),0,r.name+"_system_full");
        copy(ctx.get(),0,1,0,kShared,r.name+"_system_to_tool");
        bool first_rm=llama_memory_seq_rm(llama_get_memory(ctx.get()),0,kShared,-1);
        canonical(ctx.get(),target,kShared,target.size(),1,r.name+"_tool_suffix");
        copy(ctx.get(),1,2,0,kShared,r.name+"_tool_to_rag");
        bool second_rm=llama_memory_seq_rm(llama_get_memory(ctx.get()),1,kShared,-1);
        r.remove_ok=first_rm&&second_rm; r.supported=r.remove_ok;
        std::cout<<"repeated_remove first="<<first_rm<<" second="<<second_rm
                 <<" system_node_max="<<llama_memory_seq_pos_max(llama_get_memory(ctx.get()),0)
                 <<" tool_node_max="<<llama_memory_seq_pos_max(llama_get_memory(ctx.get()),1)<<"\n";
        canonical(ctx.get(),unrelated,kShared,unrelated.size(),2,r.name+"_rag_suffix");
    } else if (id == 15) {
        r.target=1; final_prefix=&unrelated;
        canonical(ctx.get(),unrelated,0,unrelated.size(),1,r.name);
    }
    positions(ctx.get(),r);
    finish(ctx.get(),vocab,*final_prefix,query,query_seq,c,r);
    return r;
}

Result run_state_restore(llama_model* model, const llama_vocab* vocab, const Config& c,
                         const std::vector<llama_token>& source,
                         const std::vector<llama_token>& target,
                         const std::vector<llama_token>& query) {
    Result r; r.name="S0_externalized_prefix_state"; r.unified=true; r.n_seq=3; r.target=1;
    std::vector<uint8_t> state;
    {
        auto a=context(model,c,true,3);
        canonical(a.get(),source,0,kShared,0,r.name+"_export_node");
        const size_t size=llama_state_seq_get_size(a.get(),0);
        state.resize(size);
        const size_t written=llama_state_seq_get_data(a.get(),state.data(),state.size(),0);
        std::cout<<"state_export size="<<size<<" written="<<written
                 <<" source_pos_max="<<llama_memory_seq_pos_max(llama_get_memory(a.get()),0)<<"\n";
        if(size==0||written!=size)throw std::runtime_error("sequence state export failed");
    }
    auto b=context(model,c,true,3);
    const size_t restored=llama_state_seq_set_data(b.get(),state.data(),state.size(),1);
    std::cout<<"\n[PATH "<<r.name<<"]\nkv_unified=1 n_seq_max=3 state_import_bytes="<<restored
             <<" imported_pos_min="<<llama_memory_seq_pos_min(llama_get_memory(b.get()),1)
             <<" imported_pos_max="<<llama_memory_seq_pos_max(llama_get_memory(b.get()),1)<<"\n";
    if(restored==0||llama_memory_seq_pos_max(llama_get_memory(b.get()),1)!=kShared-1)
        throw std::runtime_error("sequence state import failed");
    canonical(b.get(),target,kShared,target.size(),1,r.name+"_target_suffix");
    positions(b.get(),r); finish(b.get(),vocab,target,query,1,c,r); return r;
}

struct Diff { bool tokens=false, first=false; double max=0,mean=0; int maxid=-1; };
Diff compare(const Result& a,const Result& b) {
    Diff d; d.tokens=a.generated==b.generated; d.first=!a.generated.empty()&&!b.generated.empty()&&a.generated[0]==b.generated[0];
    if(a.logits.size()!=b.logits.size()) throw std::runtime_error("logit size mismatch");
    for(size_t i=0;i<a.logits.size();++i){double x=std::abs(double(a.logits[i])-b.logits[i]);d.mean+=x;if(x>d.max){d.max=x;d.maxid=i;}}
    d.mean/=a.logits.size(); return d;
}
bool equal(const Diff& d){return d.tokens&&d.max==0.0;}
void report(const Result& a,const Result& b){auto d=compare(a,b);std::cout<<"[COMPARE "<<a.name<<" vs "<<b.name<<"]\n"
 <<"generated_tokens_match="<<d.tokens<<" first_token_match="<<d.first<<" max_abs_logit_diff="<<d.max
 <<" mean_abs_logit_diff="<<d.mean<<" max_diff_token_id="<<d.maxid<<" lhs_top1="<<a.top1
 <<" rhs_top1="<<b.top1<<" lhs_top2="<<a.top2<<" rhs_top2="<<b.top2<<"\n";}
}

int main(int argc,char** argv){try{
    std::cout<<std::setprecision(9); Config c=args(argc,argv); llama_backend_init();
    auto mp=llama_model_default_params();mp.n_gpu_layers=c.ngl;
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(c.model.c_str(),mp),llama_model_free);
    if (!model) throw std::runtime_error("model load failed");
    const llama_vocab* vocab = llama_model_get_vocab(model.get());
    auto s=tokenize(vocab,read(c.source)),t=tokenize(vocab,read(c.target)),q=tokenize(vocab,read(c.query));
    auto u=tokenize(vocab,read("prompts/semantic_cache/prefixes/rag_llama_kv.txt"));
    int lcp=0;while(lcp<(int)std::min(s.size(),t.size())&&s[lcp]==t[lcp])++lcp;
    int tool_rag_lcp=0;while(tool_rag_lcp<(int)std::min(t.size(),u.size())&&t[tool_rag_lcp]==u[tool_rag_lcp])++tool_rag_lcp;
    std::cout<<"source_tokens="<<s.size()<<" target_tokens="<<t.size()<<" query_tokens="<<q.size()<<" lcp="<<lcp
             <<" tool_rag_lcp="<<tool_rag_lcp<<" block_size="<<kBlock<<" shared_tokens="<<kShared<<" ngl="<<c.ngl<<"\n";
    if(lcp<kShared||tool_rag_lcp<kShared||kShared%kBlock)throw std::runtime_error("fixed input invariant failed");
    std::vector<Result> r;for(int i=0;i<9;++i)r.push_back(run(i,model.get(),vocab,c,s,t,q));
    const int pairs[][2]={{0,1},{1,2},{1,3},{2,4},{3,4},{1,4},{1,5},{4,5},{1,6},{4,6},{3,7},{4,7},{4,8}};
    bool any_difference = false;
    std::cout<<"\n[SUMMARY]\n";
    for(auto& p:pairs) {
        report(r[p[0]],r[p[1]]);
        any_difference = any_difference || !equal(compare(r[p[0]], r[p[1]]));
    }
    auto eq=[&](int a,int b){return equal(compare(r[a],r[b]));};
    if(!eq(0,1))std::cout<<"diagnosis=unified_context_changes_block16_direct_output\n";
    if(!eq(1,2))std::cout<<"diagnosis=resident_source_sequence_changes_direct_target_output\n";
    if(!eq(1,3))std::cout<<"diagnosis=block16_same_shape_seq_copy_changes_output\n";
    if(eq(3,1)&&!eq(4,1))std::cout<<"diagnosis=source_suffix_or_source_residency_changes_shared_prefix_output\n";
    if(eq(5,1))std::cout<<"diagnosis=source_sequence_co_residency_is_the_trigger\n";
    if(r[6].supported&&eq(6,1)&&!eq(4,1))std::cout<<"diagnosis=source_suffix_residency_is_the_trigger\n";
    if(eq(3,1)&&eq(7,1)&&!eq(4,1))std::cout<<"diagnosis=seq_copy_timing_relative_to_source_suffix_append_matters\n";
    if(eq(4,8))std::cout<<"diagnosis=promotion_worker_share_is_not_root_cause\n";
    std::vector<Result> x;
    for(int i=9;i<=15;++i)x.push_back(run_extra(i,model.get(),vocab,c,s,t,u,q));
    Result s0=run_state_restore(model.get(),vocab,c,s,t,q);
    std::cout<<"\n[B1 SUMMARY]\n";
    report(r[1],x[0]); report(r[1],x[1]); report(r[1],x[2]);
    report(r[1],x[3]); report(r[1],x[4]); report(x[3],x[4]);
    report(x[6],x[5]); report(r[1],s0);
    std::cout<<"S1_range_restore_supported=0 reason=sequence_state_API_has_no_position_range\n";
    for(const auto& comparison : std::vector<std::pair<const Result*, const Result*>>{
            {&r[1],&x[0]}, {&r[1],&x[1]}, {&r[1],&x[2]}, {&r[1],&x[3]},
            {&r[1],&x[4]}, {&x[3],&x[4]}, {&x[6],&x[5]}, {&r[1],&s0}}) {
        any_difference = any_difference || !equal(compare(*comparison.first, *comparison.second));
    }
    model.reset();
    llama_backend_free();
    return any_difference ? 2 : 0;
}catch(const std::exception&e){std::cerr<<"[error] "<<e.what()<<"\n";return 1;}}
