#include "derep_archive.hpp"
#include <genopack/archive_set_reader.hpp>
#include <genopack/derep_view.hpp>
#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <unordered_map>
using namespace std;
namespace fs=std::filesystem;
using Builder=geodesic::DerepArchiveBuilder;
using Status=genopack::RepStatus;
struct Rep {uint32_t size=0; uint64_t locator=UINT64_MAX; int part=-1;};
using Reps=unordered_map<string, Rep>;
void require(bool condition, const string& msg) { if(!condition) throw runtime_error(msg); }
template<class F> void rows(fs::path tsv,F fn) {
 ifstream f(tsv);
 string line;
 getline(f,line);
 require(line=="accession\tsource_part\tcohort\treference_accession\tdisposition","assignment header");
 array<string,5> cells;
 while(getline(f,line)) {
  size_t start=0;
  for(int i=0;i<4;++i) {
   size_t end=line.find('\t',start);require(end!=string::npos,"bad assignment");
   cells[i].assign(line,start,end-start);start=end+1;
  }
  cells[4].assign(line,start);
  fn(cells[0],stoi(cells[1]),cells[2],cells[3],cells[4]);
 }
 require(f.eof(),"incomplete input stream");
}
int main(int argc,char**argv) try {
 require(argc==4,"native-import source-pack assignments.tsv output.gpd");
 fs::path pack=argv[1],tsv=argv[2],out=argv[3];
 Reps reps;
 uint64_t n=0,unclustered=0;
 rows(tsv,[&](auto&a,int p,auto&,auto&t,auto&d){
  ++n; bool ref=d=="reference"||d=="unresolved_reference", member=d=="member"||d=="unresolved_member";
  require(p>=0&&p<12&&(ref?(a==t):member?(!t.empty()&&a!=t):t.empty()),"invalid disposition for "+a);
  if(!t.empty()) {auto&r=reps[t];++r.size;if(ref){require(r.part==-1,"duplicate reference");r.part=p;}}
  else ++unclustered;
 });
 size_t found=0;
 for(int p=0;p<12;++p) {
  ifstream f(pack/("part_"+to_string(p)+".meta.tsv")); string line;
  require(bool(getline(f,line)) && line=="accession\tgenome_id\ttaxonomy","metadata header");
  while(getline(f,line)) {
   auto ix=line.find('\t');auto it=reps.find(line.substr(0,ix));if(it==reps.end())continue;
   auto&r=it->second;require(r.part==p && r.locator==UINT64_MAX,"unexpected source part or duplicate: "+it->first);
   auto gid=stoull(line.substr(ix+1,line.find('\t',ix+1)-ix-1));require(gid<(1ULL<<48),"GID overflow");
   r.locator=(uint64_t(p)<<48)|gid;++found;
  }
  require(f.eof(),"metadata read error");
 }
 require(found==reps.size(),"missing reference locator"); cerr<<"references "<<found<<"; accession rows "<<n<<"\n";
 {
  Builder builder({out,0,0,true,6,"Geodesic; GTDB R232 exact-source-first 1.1"});
  genopack::ArchiveSetReader src;src.open(pack,genopack::OpenMode::Lookup);builder.set_source_pack(src);src.close();
  builder.set_params({21},10000,42,43,.95f);
  rows(tsv,[&](auto&a,int,auto&,auto&t,auto&d){
   auto kind=t.empty()?Builder::Kind::Unclustered:a==t?Builder::Kind::Representative:Builder::Kind::Member;
   auto*r=kind==Builder::Kind::Representative?&reps.at(a):nullptr;
   builder.add(a,kind,t,r?r->locator:0,d=="unresolved_reference"?0:21,r?r->size:0,nullptr);
  });
  builder.finalize();
 }
 genopack::DerepView view;view.open(out);
 genopack::ArchiveSetReader live;live.open(pack,genopack::OpenMode::Lookup);
 require(view.check(live)==genopack::DerepStaleness::Valid,"source pack fingerprint mismatch");live.close();
 auto stats=view.stats();require(stats.n_genomes_indexed==n && stats.n_reps==found && stats.n_unclustered==unclustered && view.embedding_dim()==0 && view.source_n_parts()==12,"header stats");
 uint64_t scanned=0,cross=0;
 view.scan_representatives([&](uint32_t id,string_view name,uint32_t count){
  require(reps.at(string(name)).size==count&&!view.embedding_for_rep(id,{}),"cluster size or EMBD");++scanned;
 });
 require(scanned==found,"representative census");
 rows(tsv,[&](auto&a,int p,auto&,auto&t,auto&){
  auto s=view.status_for_accession(a);
  auto k=t.empty()?Status::Kind::Unclustered:a==t?Status::Kind::Representative:Status::Kind::Member;
  require(s.kind==k && (t.empty()||s.rep_accession==t),"readback mismatch: "+a);
  if(!t.empty() && reps.at(t).part!=p)++cross;
 });
 cout<<"{\"accessions\":"<<n<<",\"representatives\":"<<found<<",\"cross_part_members\":"<<cross<<",\"unclustered\":"<<unclustered<<",\"embedding_dim\":0}\n";
 return 0;
} catch(exception&e) {cerr<<e.what()<<"\n";return 1;}
