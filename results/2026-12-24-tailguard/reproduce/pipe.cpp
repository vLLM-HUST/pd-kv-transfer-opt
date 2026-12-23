// Independent costs at the first return with a recoverable prefix.
// Publication after each group of P layers. All network and service costs in ms.
// Reuse only the fixed return stream; no generated service timings feed back into it.
#define TG_NO_MAIN
#include "mirror.cpp"

struct Spec {
    string label;
    int group=1,chunk=4096;
    double queue=0,driver=0,per=0,att_share=.25;
};
struct Item{
    int delta,att,d,g;
    bool mono,typical;
};
// prefix arrivals in repeated groups of gdn,gdn,gdn,attention
double exposed(const Spec &p, const Item &x,double rate,double bw) {
    if(!x.delta)return 0;
    const double att=x.att*B*8/(bw*1e6), gd=F*8/(bw*1e6);
    const double cc=min(x.d,p.chunk)*1.e3/rate;
    double worst=0;
    for(int i=p.group;i<=40;i+=p.group){
        const int a=i/4,lin=i-a,prev=i-p.group,pa=prev/4;
        double ready=gd*lin/30+att*a/10+p.driver+(i/p.group)*p.per;
        double use=cc*((prev-pa)*(1-p.att_share)/30+pa*p.att_share/10);
        worst=max(worst,ready-p.queue-use);
    }
    return worst;
}
struct Capture: Trial{
    vector<Item> cost;
    using Trial::Trial;
    void on_return(const Entry &e,int g,int delta,int missing) override {
        if(g)cost.push_back({delta,missing,e.d,g,bool(e.mono),bool(e.typical)});
    }
};
struct Sum{
    L positive=0,remain=0,cross=0,base=0,gap=0,take=0,fg_B=0,repeat=0,zero=0,
      full=0,gt250=0,gt500=0,gt1=0,gt2=0,maxgap=0;
    double pay_ms=0,stall_ms=0,peak_ms=0,recompute_ms=0,wire_ms=0,free_ms=0;
    void add(const Item &x, double price, double rate, double bw){
        positive++;base+=x.g;gap+=x.delta;remain+=x.delta>0;
        if(!x.delta)return;
        double calc=x.delta*1e3/rate;
        double pay=min(price,calc);
        maxgap=max(maxgap,L(x.delta));
        pay_ms+=pay;peak_ms=max(peak_ms,pay);
        recompute_ms+=x.g*1.e3/rate;
        if(price<calc-1.e-8){
            take++;fg_B+=F+x.att*B;zero+=price<=1e-8;
            stall_ms+=price;wire_ms+=(F+x.att*B)*8/(bw*1e6);
        }else repeat+=x.delta;
        full+=x.att==0;
        gt250+=pay>250+1e-8;gt500+=pay>500+1e-8;gt1+=pay>1000+1e-8;gt2+=pay>2000+1e-8;
    }
};
void summarize(ostream &o, int wk,const Capture &trial,const Spec &spec,int rate) {
    Sum r[3];double bw=trial.s.fg;
    for(auto &u:trial.cost) {
        double price=exposed(spec,u,rate,bw);
        r[0].add(u,price,rate,bw);
        if(u.typical)r[1].add(u,price,rate,bw);
        if(u.mono)r[2].add(u,price,rate,bw);
    }
    for(int i=0;i<3;i++){
        auto &s=r[i];auto &m=trial.m[i];
        auto &p=trial.p;auto &c=trial.s;
        assert(s.base==m.base && s.gap==m.gap && s.positive==m.positive && s.remain==m.remain);
        if(spec.label=="serial"){
            auto z=m.z[rate==1000?0:rate==4000?1:2];
            assert(abs(z.pay_ms-s.pay_ms)<1.e-4 && s.fg_B==z.pull_B && s.take==z.take && z.repeat==s.repeat);
        }
        o<<wk<<','<<int(c.endpoints)<<','<<i<<','<<c.fg<<','<<p.k<<','<<p.name<<','<<p.boundary
         <<','<<p.att_t<<','<<rate<<','<<spec.label<<','<<spec.group<<','<<spec.chunk<<','<<spec.queue
         <<','<<spec.driver<<','<<spec.per<<','<<spec.att_share
         <<','<<m.n<<','<<m.cross<<','<<m.forward<<','<<m.starts<<','<<m.bytes<<','<<m.positive
         <<','<<m.remain<<','<<m.base<<','<<m.gap<<','<<s.take<<','<<s.fg_B<<','<<s.repeat
         <<','<<s.zero<<','<<s.full<<','<<s.gt250<<','<<s.gt500<<','<<s.gt1<<','<<s.gt2
         <<','<<s.pay_ms<<','<<s.stall_ms<<','<<s.wire_ms<<'\n';
    }
}
int main(int argc,char **argv){
    assert(argc>=3);
    ofstream o(argv[2]);assert(o);
    o<<"week,endpoints,view,bw,k,policy,t,att_t,rate,rule,group,chunk,queue,driver,layer_group_start,att_share,n,cross,forward,starts,back_B,positive,remain,base,gap,take,fg_B,repeat,zero,full,gt250,gt500,gt1,gt2,pay_ms,stall_ms,wire_ms\n"<<setprecision(14);
    int n=argc>3?stoi(argv[3]):16;
    vector<Spec> opt={{"serial",40},{"layer"},{"layer_half",1,4096,0,0,0,.5},
        {"layer_heavy",1,4096,0,0,0,.75},{"x4",4},{"x10",10},{"unbounded",1,1000000000},
        {"chunk512",1,512},{"chunk2k",1,2048},{"start100",1,4096,0,100},
        {"start500",1,4096,0,500},{"per1",1,4096,0,0,1},{"per5",1,4096,0,0,5},
        {"per5_x4",4,4096,0,0,5},{"serial_q500",40,4096,500},{"q100",1,4096,100},
        {"q500",1,4096,500},{"q1s",1,4096,1000},{"q5s",1,4096,5000}};
    for(int wk=1;wk<=n;wk++){
        stringstream f;f<<argv[1]<<'/'<<setfill('0')<<setw(2)<<wk<<".bin";
        Data d;d.load(f.str());
        for(bool ends : {false,true}){
            if(ends)use_endpoints(d);
            for(int k:{512,2048}){
                auto order=timeline(d,k,false);
                vector<Policy> pol{{k,"demand",0},{k,"lag",0},{k,"lag",1024},{k,"lag",2048},{k,"lag",4096},
                    {k,"lag",8192},{k,"pieces",0,1024},{k,"pieces",0,2048},
                    {k,"pieces",0,4096},{k,"att",0}};
                for(double bw : {.25,1.,5.}){
                    Scenario sc={"end",bw,bw,0,false,0,0,ends};
                    for(auto &p:pol){
                        if(ends && bw!=1.)continue;
                        if(bw!=1. && (p.name=="pieces" && p.att_t!=1024))continue;
                        Capture tr(d,sc,p);tr.replay(order);
                        for(int rate:{1000,4000,8000})for(auto &sp:opt){
                            if((ends || bw!=1. || rate!=4000 || k==512) && sp.label!="serial" &&
                                 sp.label!="layer" && sp.label!="q500" && sp.label!="x4" && sp.label!="chunk512")continue;
                            summarize(o,wk,tr,sp,rate);
                        }
                    }
                }
            }
        }
        o.flush();cout<<"week "<<wk<<endl;
    }
}