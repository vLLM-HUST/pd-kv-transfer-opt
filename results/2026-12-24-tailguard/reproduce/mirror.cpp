// Conditional background-writeback experiment. All times in ms, lengths in normalized
// input tokens. See mirror_pack.py for provenance. No device access. g++ -O3 -std=c++17
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <deque>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <vector>
using namespace std;
using L=long long;
constexpr L B=20480, F=64389120;
struct Run {int key,n;};
struct Row {
    L start,end;
    int seg,j,part,typical,mono,W,d,extra[3],n;
};
struct Entry:Row {vector<Run> path;int needA[3]={};};
int opt(int k) {if(k==512)return 0;if(k==2048)return 1;assert(k==8192);return 2;}
struct Data {
    int segs=0,keys=0,parts=0;
    vector<Entry> x;
    void load(const string &path) {
        ifstream in(path,ios::binary);char h[6]={};in.read(h,5);assert(string(h)=="TGMR2");
        static_assert(sizeof(int)==4 && sizeof(L)==8 && sizeof(Run)==8);
        while(in.peek()!=EOF) {
            Entry r;Row m;
            in.read((char*)&m.start,8);in.read((char*)&m.end,8);
            in.read((char*)&m.seg,44);assert(in && m.n>0 && m.start<=m.end);
            (Row&)r=m;
            r.path.resize(m.n);in.read((char*)r.path.data(),8*m.n);assert(in);
            segs=max(segs,r.seg+1);parts=max(parts,r.part+1);
            int total=0;for(auto [key,n]:r.path){total+=n;keys=max(keys,key+1);}
            assert(total*16==r.W && r.W>=r.d);
            x.push_back(move(r));
        }
    }
};
struct Cache {
    // every prefix computed at P, all Attention at P, and explicitly transmitted endpoints
    vector<int> own,attention;
    vector<set<int>> exact;
    Cache(int k):own(k),attention(k),exact(k){}
    void compute(const Entry &r) {
        for(auto [i,n]:r.path){own[i]=max(own[i],n);attention[i]=max(attention[i],n);}
    }
    void publish(const Entry &r,bool state) {
        for(auto [i,n]:r.path)attention[i]=max(attention[i],n);
        if(state){auto [i,n]=r.path.back();exact[i].insert(n);}
    }
    pair<int,int> hit(const Entry &r)const{
        int a=0,h=0;bool still=true;
        for(auto [i,n]:r.path){
            if(still){h=max(h,a+min(n,own[i]));still=(n<=own[i]);}
            if(!exact[i].empty()){
                auto it=exact[i].upper_bound(n);
                if(it!=exact[i].begin())h=max(h,a+*prev(it));
            }
            a+=min(n,attention[i]);if(attention[i]<n)break;
        }
        assert(h<=a);return {16*h,16*a};
    }
};
int common(const Entry &a,const Entry &b){
    int v=0;
    for(size_t j=0;j<min(a.path.size(),b.path.size());++j) {
        if(a.path[j].key!=b.path[j].key)break;
        v+=min(a.path[j].n,b.path[j].n);
        if(a.path[j].n!=b.path[j].n)break;
    }
    return 16*v;
}
struct Scenario {
    string tag;double bg,fg;int group;bool early;double overhead;
    double setup=0.;bool endpoints=false;
};
struct Policy {
    int k;string name;int boundary;int att_t=0;
};
struct Meter {
    L n=0,local=0,p=0,d=0,cross=0,base=0,gap=0,positive=0,remain=0,need_att=0;
    L starts=0,states=0,bytes=0,late=0,stale=0,stale_bytes=0,overwritten=0,readyA=0;
    L forward=0,late_same=0,late_shared=0,align=0,race_won=0;
    double busy=0;
    struct Z {
        L gt250=0,gt500=0,gt1=0,gt2=0,take=0,pull_B=0,repeat=0;
        double base_ms=0,pay_ms=0,race_ms=0,ms_saved_on_wire=0;
    };
    Z z[3];static constexpr int rates[]={1000,4000,8000};
};
struct Link {
    int active=-1;L bytes=0;bool ckpt=false;
    double until=0;
    deque<int> q;
};
string header="week,case,k,policy,t,view,p_rate,n,local,p,d,cross,base,gap,positive,remain,need_att,starts,states,bytes,late,stale,stale_bytes,overwritten,readyA,forward,late_same,late_shared,align,busy,gt250,gt500,gt1,gt2,take,pull_B,repeat,base_ms,pay_ms,race_ms,ms_saved_on_wire";
void emit(ostream &f,int wk,const Scenario &s,const Policy &p,int idx,const Meter &m){
    for(int i=0;i<3;i++){
        const auto &z=m.z[i];
        assert(m.base>=m.gap && m.gap>=m.need_att && z.pay_ms<=z.base_ms+1e-4 && z.race_ms<=z.pay_ms+1e-4);
        f<<wk<<','<<s.tag<<','<<p.k<<','<<(p.name=="pieces"?"att"+to_string(p.att_t):p.name)<<','<<p.boundary<<','<<idx<<','<<Meter::rates[i]
         <<','<<m.n<<','<<m.local<<','<<m.p<<','<<m.d<<','<<m.cross<<','<<m.base<<','<<m.gap
         <<','<<m.positive<<','<<m.remain<<','<<m.need_att<<','<<m.starts<<','<<m.states<<','<<m.bytes
         <<','<<m.late<<','<<m.stale<<','<<m.stale_bytes<<','<<m.overwritten<<','<<m.readyA
         <<','<<m.forward<<','<<m.late_same<<','<<m.late_shared<<','<<m.align<<','<<m.busy
         <<','<<z.gt250<<','<<z.gt500<<','<<z.gt1<<','<<z.gt2<<','<<z.take<<','<<z.pull_B<<','<<z.repeat
         <<','<<z.base_ms<<','<<z.pay_ms<<','<<z.race_ms<<','<<z.ms_saved_on_wire<<'\n';
    }
}
vector<int> timeline(const Data &d,int k,bool early){
    vector<int> v(d.x.size());iota(v.begin(),v.end(),0);
    if(early){
        stable_sort(v.begin(),v.end(),[&](int i,int j){return d.x[i].start<d.x[j].start;});
    }else{
        auto tick=[&](int i){auto &r=d.x[i];return r.j && r.d<=k?r.end:r.start;};
        stable_sort(v.begin(),v.end(),[&](int i,int j){return tick(i)<tick(j);});
    }
    vector<int> count(d.segs);
    for(int i:v)assert(d.x[i].j==count[d.x[i].seg]++);
    return v;
}
struct Trial {
    const Data &data;Scenario s;Policy p;
    Cache cache;vector<Link> links;
    vector<int> newest,last,period,serial;
    Meter m[3];
    Trial(const Data &d,const Scenario &t,const Policy &f):data(d),s(t),p(f),cache(d.keys),
        links(s.group==0?d.parts:s.group==1?1:d.segs),newest(d.segs,-1),last(d.segs,-1),
        period(d.segs),serial(d.x.size()){}
    template<class T> void add(const Entry &r,T act){
        act(m[0]);if(r.typical)act(m[1]);if(r.mono)act(m[2]);
    }
    void expire(int seg){
        if(newest[seg]<0)return;
        add(data.x[newest[seg]],[&](Meter &m){m.overwritten++;});
        newest[seg]=-1;
    }
    bool send(Link &l,int u,double now){
        auto &e=data.x[u];auto [h,a]=cache.hit(e);
        if(e.W==h)return false;
        L deficit=e.W-h;
        bool endpoint=true;
        if(p.name=="lag" && deficit<p.boundary)return false;
        if(p.name=="period" && serial[u]%p.boundary)return false;
        if(p.name=="split")endpoint=(deficit>=p.boundary);
        if(p.name=="att")endpoint=false;
        if(p.name=="pieces"){
            endpoint=(p.boundary>0 && deficit>=p.boundary);
            if(!endpoint && (e.W-a)<p.att_t)return false;
        }
        L bytes=(e.W-a)*B+(endpoint?F:0LL);
        if(!bytes)return false;
        l.active=u;l.bytes=bytes;l.ckpt=endpoint;
        double duration=bytes*8/(s.bg*1.e6)+s.overhead;
        l.until=now+duration;
        add(e,[&](Meter &m){m.bytes+=bytes;m.starts++;m.states+=endpoint;m.busy+=duration;});
        return true;
    }
    void flush(Link &l,double now){
        while(l.active>=0 && l.until<=now+1e-8){
            const auto &e=data.x[l.active];
            cache.publish(e,l.ckpt);
            if(last[e.seg]>l.active)add(e,[&](Meter &m){m.stale++;m.stale_bytes+=l.bytes;});
            l.active=-1;
            while(!l.q.empty()){
                int u=l.q.front();l.q.pop_front();
                auto &b=data.x[u];
                if(newest[b.seg]!=u)continue;
                newest[b.seg]=-1;
                if(send(l,u,l.until))break;
            }
        }
    }
    // Optional analysis hook. The standard replay does not change when it is not used.
    virtual void on_return(const Entry &,int,int,int) {}
    void pull(const Entry &e,Link &l,double now){
        int seg=e.seg;
        expire(seg);last[seg]=int(&e-data.x.data());period[seg]=0;
        int M=e.W-e.d;
        auto [h,a]=cache.hit(e);assert(h<=a && (a<=M || s.endpoints) && h<=M);
        int delta=M-h,g=e.extra[opt(p.k)],missing=max(0,M-a);
        assert(delta<=g && g<=M);
        if(p.name=="demand")assert(g==delta && (s.endpoints?e.needA[opt(p.k)]:g)==missing);
        on_return(e,g,delta,missing);
        int same=0,ar=a,hr=h;
        if(l.active>=0 && data.x[l.active].seg==seg){
            const auto &u=data.x[l.active];
            int cut=common(e,u);assert(s.endpoints || cut<=M);
            same=1;
            ar=max(a,cut);if(cut==u.W && l.ckpt)hr=max(h,cut);
        }
        double remain=same?max(0.,l.until-now):0.;
        add(e,[&](Meter &m){
            m.cross++;m.p+=e.d;m.base+=g;m.gap+=delta;m.positive+=(g>0);m.remain+=(delta>0);
            m.need_att+=missing;m.readyA+=(g && !missing);m.forward+=F+e.d*B;
            m.late+=(delta>0 && l.active>=0);m.late_same+=(delta>0 && same);
            m.late_shared+=(delta>0 && !same && l.active>=0);m.align+=(delta==0 && g>0);
            for(int i=0;i<3;i++){
                auto &z=m.z[i];
                auto time=[&](int d,int a){
                    if(!d)return 0.;
                    return min(d*1.e3/Meter::rates[i],(max(0,a)*B+F)*8/(s.fg*1.e6)+s.setup);
                };
                double ms=time(delta,missing),base=time(g,s.endpoints?e.needA[opt(p.k)]:g);
                bool choose=delta && ms<delta*1.e3/Meter::rates[i]-1e-9;
                z.base_ms+=base;z.pay_ms+=ms;
                z.gt250+=ms>.25e3;z.gt500+=ms>.5e3;z.gt1+=ms>1e3;z.gt2+=ms>2e3;
                z.take+=choose;z.pull_B+=choose?missing*B+F:0;
                z.repeat+=choose?0:delta;
                if(same){
                    double opt_wait=remain+time(M-hr,M-ar);
                    z.race_ms+=min(ms,opt_wait);
                }else z.race_ms+=ms;
                z.ms_saved_on_wire+=time(delta,delta)-ms;
            }
        });
        // Foreground service is evaluated in isolation. This chain cannot submit its next
        // turn until its recorded end. No other chain may share this P prefix.
        if(s.endpoints)cache.publish(e,true);else cache.compute(e);
    }
    void replay(const vector<int>& order) {
        for(int u:order){
            const auto &e=data.x[u];int v=e.seg;
            if(!e.j){if(s.endpoints)cache.publish(e,true);else cache.compute(e);continue;}
            bool local=(e.d<=p.k);
            Link &l=links[s.group==0?e.part:s.group==1?0:e.seg];
            double now=local && !s.early?e.end:e.start;
            flush(l,now);
            add(e,[&](Meter &m){m.n++;if(local){m.local++;m.d+=e.d;}});
            if(!local){pull(e,l,now);continue;}
            if(p.name=="demand")continue;
            serial[u]=++period[v];
            // Keep only the newest queued (not yet started) update per session.
            // No in-progress packet is withdrawn. A new branch may replace an old one.
            expire(v);
            if(l.active<0)send(l,u,now);
            else{l.q.push_back(u);newest[v]=u;}
        }
        for(auto &l:links)flush(l,1.e25);
        for(auto &a:m)assert(a.n==a.local+a.cross);
    }
};

// Recalculate the threshold placement and the no-writeback work on exact previous
// input ends only, no dense recurring checkpoints. Segment order in Data never changes.
void use_endpoints(Data &d){
    Cache past(d.keys);Cache t0(d.keys),t1(d.keys),t2(d.keys);
    for(auto &e:d.x){
        int M=past.hit(e).first;
        e.d=e.W-M;past.publish(e,true);
        for(int k:{512,2048,8192}){
            auto &t=(k==512?t0:(k==2048?t1:t2));
            int g=0;
            if(!e.j || e.d>k){
                auto [h,a]=t.hit(e);
                g=M-h;e.needA[opt(k)]=max(0,M-a);
                assert(g>=0);
                t.publish(e,true);
            }
            e.extra[opt(k)]=g;
        }
    }
}

#ifndef TG_NO_MAIN
int main(int argc,char **argv){
    assert(argc>=3);
    int n=argc>3?stoi(argv[3]):16;
    vector<Scenario> all{{"end",1,1,0,false,0},{"early",1,1,0,true,0},
         {"fast",5,5,0,false,0},{"slow",.25,.25,0,false,0},
         {"quarter",.25,1,0,false,0},{"tenth",.1,1,0,false,0},
         {"private",1,1,2,false,0},{"shared",1,1,1,false,0},
         {"copy500",1,1,0,false,500}};
    string mode=argc>4?argv[4]:"std";
    assert(mode=="std" || mode=="grid" || mode=="endpoints");
    if(mode!="std"){
        all={{"end",1,1,0,false,0},{"fast",5,5,0,false,0},{"slow",.25,.25,0,false,0},
             {"start100",1,1,0,false,100,100},{"start500",1,1,0,false,500,500},
             {"quarter",.25,1,0,false,0}};
        for(auto &s:all)s.endpoints=mode=="endpoints";
    }
    ofstream f(argv[2]);assert(f);f<<header<<'\n'<<setprecision(14);
    for(int wk=1;wk<=n;wk++){
        stringstream name;name<<argv[1]<<'/'<<setfill('0')<<setw(2)<<wk<<".bin";
        Data d;d.load(name.str());if(mode=="endpoints")use_endpoints(d);
        for(int k:{512,2048,8192}){
            vector<Policy> pol{{k,"demand",0},{k,"att",0}};
            for(int v:{0,512,1024,2048,4096,8192,16384,32768})pol.push_back({k,"lag",v});
            for(int v:{512,1024,2048,4096,8192,16384,32768})pol.push_back({k,"split",v});
            for(int v:{2,4,8,16,32})pol.push_back({k,"period",v});
            if(mode!="std"){
                if(k==8192)continue;
                pol.resize(2);
                for(int v: {0,256,512,768,1024,1280,1536,1792,2048,2304,2560,2816,3072,3328,3584,3712,3840,3968,4096,4224,4352,4608,4864,5120,5632,6144,7168,8192,10240,12288,16384,24576,32768,65536})
                    pol.push_back({k,"lag",v});
                for(int v: {128,256,384,512,768,1024,1536,2048,2560,3072,3584,4096,5120,6144,8192,12288,16384}){
                    pol.push_back({k,"pieces",0,v});
                    if(v%512==0 && v<=8192) for(int w:{2048,3072,4096,5120,6144,8192,16384})
                        if(w>v)pol.push_back({k,"pieces",w,v});
                }
            }
            auto at=timeline(d,k,true),end=timeline(d,k,false);
            for(auto &s:all){
                if(k==8192 && s.tag!="end" && s.tag!="early")continue;
                for(auto &p:pol) {
                    if(mode!="std" && s.tag!="end"){
                        if(p.name=="pieces" && (p.boundary && !(p.att_t==1024 || p.att_t==2048 || p.att_t==4096)))continue;
                        if((p.name=="lag" && p.boundary%512) || (p.name=="pieces" && p.att_t%512))continue;
                    }
                    if(mode=="std" && s.tag!="end" && s.tag!="early" &&
                          ((p.name=="period" && p.boundary!=4) || p.boundary==512 || p.boundary==32768))continue;
                    Trial tr(d,s,p);
                    tr.replay(s.early?at:end);
                    for(int i=0;i<3;i++)emit(f,wk,s,p,i,tr.m[i]);
                }
            }
        }
        f.flush();cout<<"week "<<wk<<" "<<d.x.size()<<" rows"<<endl;
    }
}
#endif
