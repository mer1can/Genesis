#include "CognitiveNetwork.h"
#include <iostream>
#include <stdexcept>
int main(){
    CognitiveNetwork n;
    Stimulus dog{{.8f,.4f,.9f},"dog",{.3f,.9f,.6f}};
    Stimulus cat{{.2f,.7f,.5f},"cat",{.6f,.2f,.8f}};
    n.learn(dog);n.learn(dog);n.learn(cat);
    int passed=0, failed=0;
    auto check=[&](bool ok,const char* name){std::cout<<(ok?"PASS: ":"FAIL: ")<<name<<'\n';ok?++passed:++failed;};
    auto word=[&](auto m){return m?n.language.recall(m->languageID):std::string("unknown");};
    check(n.ams.memorySize()==2,"Two associations");
    check(n.ams.recallByVisual(0)->strength==2,"Repeated exposure");
    check(word(n.ams.recallByAuditory(1))=="cat","Auditory recall");
    check(word(n.ams.recallByVisual(0))=="dog","Visual recall");
    check(n.ams.recallByLanguage(0)->auditoryID==0,"Language recall");
    {RecallSession s(n.ams);n.visualLink.publish({.81f,.39f,.88f},s);check(word(s.recall())=="dog","Visual similarity");}
    {RecallSession s(n.ams);n.auditoryLink.publish({.32f,.88f,.61f},s);check(word(s.recall())=="dog","Auditory similarity");}
    {RecallSession s(n.ams);n.auditoryLink.publish({.1f,.1f,.1f},s);check(!s.recall()&&n.hearing.memorySize()==2,"Unknown query does not learn");}
    {RecallSession s(n.ams);n.visualLink.publish(dog.visualData,s);n.auditoryLink.publish(cat.auditoryData,s);check(word(s.recall())=="dog","Vision dominates conflict");}
    {RecallSession s(n.ams);n.visualLink.publish(dog.visualData,s,.2f);n.auditoryLink.publish(cat.auditoryData,s);check(word(s.recall())=="cat","Audio dominates when visibility poor");}
    {RecallSession s(n.ams);n.languageLink.publish("cat",s);check(word(s.recall())=="cat","Language-only evidence");}
    n.ams.bind(0,0,1);
    check(n.ams.rank({{Modality::Visual,{0,1},1}}).size()==2,"Competing associations retained");
    {RecallSession s(n.ams);n.visualLink.publish(dog.visualData,s,2.f/3.f);n.auditoryLink.publish(cat.auditoryData,s);check(!s.recall(),"Balanced contradiction remains unresolved");}
    std::cout<<passed<<" passed, "<<failed<<" failed\n";return failed?1:0;
}
