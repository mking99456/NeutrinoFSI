// Batch tag requested absorption entries. Run in the same ROOT/GENIE environment as InspectGHEP.C.
#ifdef __CLING__

#pragma cling add_include_path("$LOG4CPP_FQ_DIR/include")
#pragma cling add_include_path("$LIBXML2_FQ_DIR/include")
#pragma cling add_include_path("$LIBXML2_FQ_DIR/include/libxml2")
#pragma cling add_include_path("$GENIE_FQ_DIR/include")
#pragma cling add_include_path("$GENIE_FQ_DIR/include/GENIE")

#pragma cling load("libEG")
#pragma cling load("libPhysics")
#pragma cling load("liblog4cpp")
#pragma cling load("libxml2")

#pragma cling load("libGFwMsg")
#pragma cling load("libGFwParDat")
#pragma cling load("libGFwAlg")
#pragma cling load("libGFwInt")
#pragma cling load("libGFwGHEP")
#pragma cling load("libGFwUtl")

// Additional GENIE libraries
#pragma cling load("libGFwEG")
#pragma cling load("libGFwNtp")

#endif

#include "TFile.h"
#include "TTree.h"
#include "TSystem.h"
#include "TClass.h"
#include <fstream>
#include <sstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <string>
#include <set>
#include <cstdio>
#include <cstdlib>
#if __has_include("GENIE/Framework/Ntuple/NtpMCEventRecord.h")
#include "GENIE/Framework/Ntuple/NtpMCEventRecord.h"
#include "GENIE/Framework/EventGen/EventRecord.h"
#include "GENIE/Framework/GHEP/GHepParticle.h"
#include "GENIE/Framework/GHEP/GHepStatus.h"
#include "GENIE/Framework/ParticleData/PDGCodes.h"
#include "GENIE/Physics/HadronTransport/INukeHadroFates.h"
#else
#include "Framework/Ntuple/NtpMCEventRecord.h"
#include "Framework/EventGen/EventRecord.h"
#include "Framework/GHEP/GHepParticle.h"
#include "Framework/GHEP/GHepStatus.h"
#include "Framework/ParticleData/PDGCodes.h"
#include "Physics/HadronTransport/INukeHadroFates.h"
#endif

#if __has_include("GENIE/Physics/HadronTransport/INukeHadroFates2018.h")
#include "GENIE/Physics/HadronTransport/INukeHadroFates2018.h"
#elif __has_include("Physics/HadronTransport/INukeHadroFates2018.h")
#include "Physics/HadronTransport/INukeHadroFates2018.h"
#elif __has_include("GENIE/Physics/HadronTransport/INukeHadroFates.h")
#include "GENIE/Physics/HadronTransport/INukeHadroFates.h"
#else
#include "Physics/HadronTransport/INukeHadroFates.h"
#endif

namespace QDTag {
// Historical hasCluster definition: check FirstMother ancestry of ALL nucleons,
// not just stable final-state nucleons. Do not infer mechanism from multiplicity.
struct Info { bool abs=false, cluster=false, ancestryOK=true; int np=0,nn=0; };
Info inspect(const genie::EventRecord& ev) {
  Info r; const int n=ev.GetEntries();
  for(int i=0;i<n;++i) {
    const auto* p=ev.Particle(i); if(!p) {r.ancestryOK=false; continue;}
    if(p->RescatterCode()==int(genie::kIHAFtAbs)) r.abs=true;
    int code=p->Pdg();
    if(std::abs(code)!=genie::kPdgProton && std::abs(code)!=genie::kPdgNeutron) continue;
    if(p->Status()==genie::kIStStableFinalState) {
      if(code==genie::kPdgProton) ++r.np;
      if(code==genie::kPdgNeutron) ++r.nn;
    }
    int mom=p->FirstMother(); std::set<int> seen;
    while(mom>=0) {
      if(mom>=n || !seen.insert(mom).second) {r.ancestryOK=false; break;}
      const auto* m=ev.Particle(mom); if(!m) {r.ancestryOK=false; break;}
      if(m->Pdg()==genie::kPdgCompNuclCluster) r.cluster=true;
      mom=m->FirstMother();
    }
  }
  return r;
}
// status: 0=verified tag, 1=read failure, 2=event ID mismatch,
// 3=no hA absorption rescatter flag, 4=invalid ancestry, 5=pair size mismatch.
// nP/nN are stored as independent cross-checks, not used to infer the mechanism.
void pair(const std::string& ghep,const std::string& req,const std::string& out,long long expected) {
  for (const char* name : {
      "genie::NtpMCEventRecord",
      "genie::EventRecord",
      "genie::GHepParticle"
  }) {
      auto* cls = TClass::GetClass(name);

      if (!cls || !cls->IsLoaded()) {
	  throw std::runtime_error(
	      std::string("Missing ROOT dictionary: ") + name
	  );
      }
  }
  TFile f(ghep.c_str(),"READ");
  if(f.IsZombie()) throw std::runtime_error("Cannot open GHEP file");
  auto* t=dynamic_cast<TTree*>(f.Get("gtree"));
  if(!t || !t->GetBranch("gmcrec")) throw std::runtime_error("Missing gtree/gmcrec");
  genie::NtpMCEventRecord* rec=nullptr;
  std::ifstream in(req); std::ofstream os(out+".tmp");
  if(!in || !os) throw std::runtime_error("Cannot open request/output");
  auto* recClass = TClass::GetClass(
      "genie::NtpMCEventRecord"
  );

  const int bindStatus = t->SetBranchAddress(
      "gmcrec",
      static_cast<void*>(&rec),
      recClass,
      kOther_t,
      true
  );

  std::cout << "gmcrec binding status: "
	    << bindStatus << std::endl;

  if (bindStatus < 0) {
      throw std::runtime_error(
	  "Cannot bind gmcrec: status " +
	  std::to_string(bindStatus)
      );
  }
  long long entry,iev; long long written=0;
  while(in >> entry >> iev) {
    int status=0,tag=0,np=-1,nn=-1; long long actual=-1;
    if(t->GetEntries()!=expected) status=5;
    else if(entry<0 || entry>=expected || t->GetEntry(entry)<=0 || !rec || !rec->event) status=1;
    else {
      actual=rec->hdr.ievent;
      if(actual!=iev) status=2;
      else {
        auto r=inspect(*rec->event); np=r.np; nn=r.nn;
        if(!r.abs) status=3;
        else if(!r.ancestryOK) status=4;
        else tag=r.cluster?2:1;
      }
    }
    os<<entry<<'\t'<<iev<<'\t'<<actual<<'\t'<<tag<<'\t'<<status<<'\t'<<np<<'\t'<<nn<<'\n'; ++written;
  }
  t->ResetBranchAddresses(); delete rec;
  os.close(); if(!os || !in.eof()) throw std::runtime_error("Request/output failure");
  if(std::rename((out+".tmp").c_str(),out.c_str())!=0) throw std::runtime_error("Cannot publish tag output");
  std::cout<<"TAGGED "<<written<<" requested entries: "<<ghep<<std::endl;
}
}
void TagGHEPAbs(const char* manifest) {
  std::ifstream in(manifest); if(!in) {std::cerr<<"Cannot read manifest"<<std::endl; gSystem->Exit(1); return;}
  std::string line;
  while(std::getline(in,line)) {
    std::istringstream ss(line); std::string ghep,req,out,n;
    if(!std::getline(ss,ghep,'\t') || !std::getline(ss,req,'\t') || !std::getline(ss,out,'\t') || !std::getline(ss,n)) {
      std::cerr<<"Malformed manifest row"<<std::endl; gSystem->Exit(2); return;
    }
    try { QDTag::pair(ghep,req,out,std::stoll(n)); }
    catch(const std::exception& e) {std::cerr<<"PAIR FAILED "<<ghep<<": "<<e.what()<<std::endl;}
  }
}
