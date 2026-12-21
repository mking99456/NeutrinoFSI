// ROOT + GENIE v3 UPS environment. Verify event ID before using entry alignment.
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
#endif
#include "TFile.h"
#include "TTree.h"
#include <iostream>
#include <stdexcept>
#if __has_include("GENIE/Framework/Ntuple/NtpMCEventRecord.h")
#include "GENIE/Framework/Ntuple/NtpMCEventRecord.h"
#include "GENIE/Framework/EventGen/EventRecord.h"
#else
#include "Framework/Ntuple/NtpMCEventRecord.h"
#include "Framework/EventGen/EventRecord.h"
#endif
void InspectGHEP(const char* path, Long64_t entry=0, Long64_t expectedIev=-1) {
  TFile f(path,"READ");
  if(f.IsZombie()) throw std::runtime_error("Cannot open GHEP file");
  auto* t=dynamic_cast<TTree*>(f.Get("gtree"));
  if(!t || !t->GetBranch("gmcrec")) throw std::runtime_error("Missing gtree/gmcrec");
  genie::NtpMCEventRecord* rec=nullptr;
  if(t->SetBranchAddress("gmcrec",&rec)<0) throw std::runtime_error("Cannot bind gmcrec");
  if(entry<0 || entry>=t->GetEntries() || t->GetEntry(entry)<=0 || !rec || !rec->event) throw std::runtime_error("Invalid entry");
  std::cout<<"GHEP entry="<<entry<<", hdr.ievent="<<rec->hdr.ievent<<std::endl;
  if(expectedIev>=0 && rec->hdr.ievent!=expectedIev) throw std::runtime_error("Event-number mismatch; verify pairing and indexing before interpreting");
  if(expectedIev<0) std::cout<<"WARNING: no event ID supplied; pairing unverified"<<std::endl;
  std::cout << *(rec->event) << std::endl;
  t->ResetBranchAddresses();
  delete rec;
}
