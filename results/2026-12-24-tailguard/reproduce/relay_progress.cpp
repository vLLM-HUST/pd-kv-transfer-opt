// A causal source-completion experiment with immediate cancellation and a reusable prefix.
// This is work/transfer accounting on one ideal independent link per request, NOT throughput.
// Compile: g++ -O3 -std=c++17 relay_progress.cpp -o relay_progress
// Run: relay_progress SCRATCH OUT/relay_progress.csv [swe|weka|free]
#define RELAY_LIB
#include "relay_free.cpp"
struct R {
    int seq,j,W,fresh,out,usual,complete,mono,n;vector<Run> path;
};
struct ChainData {
    vector<R> x;int keys=0;
    void open(const string& root,string lab,int wk){
        if(lab=="free"){
            ostringstream num;num<<setw(2)<<setfill('0')<<wk;
            string base=root+"/free_reduced/mirror/";
            Data d;d.load(base+num.str()+".bin");keys=d.keys;
            ifstream in(base+"out"+num.str()+".bin",ios::binary);
            for(auto& e:d.x){
                More m;in.read((char*)&m,sizeof(m));assert(in);
                assert(e.j==m.j && e.W==m.w && e.d==m.fresh);
                R r{e.seg,e.j,e.W,e.d,m.out,e.typical,m.complete,e.mono,e.n,move(e.path)};
                for(auto& a:r.path)a.n*=16;x.push_back(move(r));
            }
            assert(in.peek()==EOF);
        }else{
            ifstream in(root+"/relay/"+lab+".rad",ios::binary);
            char h[6]={};in.read(h,5);assert(string(h)=="TGCD1");
            while(in.peek()!=EOF){
                R r;int a[9];in.read((char*)a,36);assert(in && a[8]>0);
                r={a[0],a[1],a[2],a[3],a[4],a[5],a[6],a[7],a[8],{}};
                r.path.resize(r.n);
                in.read((char*)r.path.data(),8*r.n);assert(in);
                for(auto p:r.path)keys=max(keys,p.key+1);
                x.push_back(move(r));
            }
        }
        assert(keys>0);
    }
};
int best(const R& r, const vector<int>& seen){
    int cnt=0;
    for(auto [i,n]:r.path){cnt+=min(seen[i],n);if(seen[i]<n)break;}
    return cnt;
}
void storeP(const R& r,vector<int>& seen,int extent){
    assert(extent>=0&&extent<=r.W);
    for(auto [i,n]:r.path){
        if(extent<=0)break;
        seen[i]=max(seen[i],min(n,extent));extent-=min(n,extent);
    }
    assert(!extent);
}
L up(L v,L a){return (v+a-1)/a*a;}
struct T {
    int rate;        // positions of attention payload sent during one source decode step
    int F;           // fixed state, in units of one position
    int unit;        // reusable boundary, also physical padding of tail
    int chunk;       // quantum already committed to transfer once started
    int hand;        // extra steps sent before cancellation takes effect
    int cap;         // trial limit in ADDITIONAL generated tokens, -1 unlimited
    int H;           // percent threshold
    string kind;
    int arg;
    bool front=false;
    bool drop=false;
    int shield=0;  // 1 = eager compensation, 2 = start at original simulated deadline
};
struct Total {
    L n=0,output=0,low=0,test=0,cancel=0,selected=0,src=0,src0=0,done=0,more=0,more_work=0;
    L raw=0,wire=0,gross=0,repay=0,merit=0,repay_n=0,maxrepay=0,inflight=0,loss=0;
    L delay=0,accel=0,delay_n=0,assoc=0,m1=0,m5=0,maxwait=0;
    L trial=0,overflow=0,extra_hits=0,chasing=0,transfer=0,over1=0,sessions=0,first=0;
    L rescue=0,rescue_w=0,hold_work=0,new_context=0; double reads=0,reads_ref=0,stepsq=0,stepsq_ref=0;
};
void emit(ostream& o,string data,int week,int group,T p,const Total& z){
    o<<data<<','<<week<<','<<group<<','<<p.rate<<','<<p.F<<','<<p.unit<<','<<p.chunk<<','<<p.hand<<','<<p.cap
     <<','<<p.H<<','<<p.kind<<','<<p.arg<<','<<p.front<<','<<p.drop<<','<<z.n<<','<<z.output<<','<<z.low<<','
     <<z.test<<','<<z.selected<<','<<z.done<<','<<z.cancel<<','<<z.src0<<','<<z.src<<','<<z.more<<','<<z.more_work
     <<','<<z.raw<<','<<z.wire<<','<<z.gross<<','<<z.repay<<','<<z.repay_n<<','<<z.maxrepay<<','<<z.inflight<<','<<z.loss
     <<','<<z.delay<<','<<z.accel<<','<<z.delay_n<<','<<z.assoc<<','<<z.m1<<','<<z.m5<<','<<z.maxwait
     <<','<<z.trial<<','<<z.overflow<<','<<z.extra_hits<<','<<z.chasing<<','<<z.transfer<<','<<z.over1<<','<<z.sessions<<','<<p.shield<<','<<z.rescue<<','<<z.rescue_w<<','<<z.hold_work<<','<<setprecision(17)<<z.reads<<','<<z.reads_ref<<','<<z.stepsq<<','<<z.stepsq_ref<<'\n';
}
bool choose(const T& p,int streak,L hp,L hm,L size,L w,bool bp,bool bm,L last_cost){
    if(p.kind=="sync")return false;
    if(p.kind=="all" || p.kind=="P")return true;
    if(p.kind=="reset")return bp;
    if(p.kind=="repeat")return streak>=p.arg;
    if(p.kind=="bytes")return bp && (size-p.F)>=p.arg;
    if(p.kind=="hit")return (hp*100<w*p.arg) && bp;
    if(p.kind=="limit")return true;
    if(p.kind=="previous")return bp && last_cost<=p.arg;
    if(p.kind=="weighted")return bp && size>=p.arg*(last_cost+1);
    if(p.kind=="probation")return bp && streak>=2;
    assert(false);return false;
}
// Ideal uninterrupted generation after a free first token on selected requests.
// MD catches up for free. Any pause only appears after a source trial limit.
// high-hit direct requests instead wait for MD before the first token.
L expose(L bytes,L tokens,bool route,const T& p){
    if(!route)return bytes;
    if(p.cap<0 || tokens<=p.cap)return 0;
    return max(0LL,bytes-L(p.cap)*p.rate);
}
L work(L bytes,L tokens,bool route,const T& p){
    return route?min({bytes/p.rate,tokens,p.cap<0?tokens:L(p.cap)}):0;
}
void run(const ChainData& d,const T& p,string lab,int wk,ostream& out,bool split){
    vector<int> prefix(d.keys);
    int streak=0,recent=10000,idx0=0;L last=0,lastnew=0,lastw=0,deficit=0;int lastpct=0;
    array<Total,4> totals{};bool exposed=false;
    for(const R& r:d.x){
        if(!r.j){
            streak=0;storeP(r,prefix,r.W);last=0;lastnew=0;lastw=r.W;lastpct=0;recent=10000;deficit=0;idx0=0;exposed=false;continue;
        }
        const L hp=(r.W-r.fresh)/p.unit*p.unit;
        L hm=best(r,prefix)/p.unit*p.unit;
        assert(hm<=hp);
        bool bp=hp*100<L(r.W)*p.H,bm=hm*100<L(r.W)*p.H;
        streak=bp?streak+1:0;
        bool restore=p.shield>0 && hm<hp && !bp;
        bool use=restore || (p.kind=="P"?bp:bm);
        if(p.shield)assert(p.kind!="P" && p.kind!="sync" && p.kind!="probation");
        L size=up(r.W,p.unit)-hp+p.F;
        bool eligible=false;
        if(p.kind=="within")eligible=bp && recent<=p.arg;
        else if(p.kind=="prevnew")eligible=bp && lastnew>=p.arg;
        else if(p.kind=="prevshare")eligible=bp && lastpct>=p.arg;
        else if(p.kind=="changed")eligible=bp && hp*100<lastw*p.arg;
        else if(p.kind=="ratio")eligible=bp && size*100>=p.arg*max(1LL,lastw);
        else if(p.kind=="ema")eligible=bp && deficit>=p.arg;
        else if(p.kind=="depth")eligible=bp && idx0>=p.arg;
        else if(p.kind=="keep")eligible=use;
        else if(p.kind=="endpoints")eligible=bp;
        else eligible=use && choose(p,streak,hp,hm,size,r.W,bp,bm,last);
        L cost=r.out-1;assert(cost>=0);
        L full=up(r.W,p.unit)-hm+p.F,extra=full-size;
        L wait=(p.kind=="probation"&&eligible)?min(cost,L(p.arg))*p.rate:0;
        L offset=restore&&p.shield==2?size:0;
        L base=work(size,cost,bp,p),local=work(full+wait-offset,cost,use,p);
        bool ended=use&&cost==local;
        L sent=full;L v=hm;
        if(eligible&&ended){
            sent=min(full,up(max(0LL,offset+(cost+p.hand)*p.rate-wait),p.chunk));
            if(p.kind=="keep"){
                L needed=max(0LL,up((L(r.W)*p.arg+99)/100,p.unit)-hm);
                sent=max(sent,min(full,up(needed,p.chunk)));
            }
            if(p.kind=="endpoints" && full-sent<L(p.arg)*p.rate)sent=full;
            if(p.kind=="limit"){
                // Leave no more than arg units of reusable Attention missing.
                L needed=max(0LL,r.W/p.unit*p.unit-hm-p.arg);
                if(needed>0)sent=p.drop?full:max(sent,min(full,up(needed+(p.front?p.F:0),p.chunk)));
            }
        }
        assert(0<=sent&&sent<=full);
        bool cut=sent<full;
        if(!cut)v=r.W;
        else if(!p.drop)v=min(L(r.W),hm+max(0LL,sent-(p.front?p.F:0))/p.unit*p.unit);
        storeP(r,prefix,v);
        if(p.kind=="limit")assert(extra<=p.arg);
        if(!cut)assert(v==r.W);
        if(p.kind=="sync")assert(!extra&&sent==size&&use==bp);
        L added=offset+expose(full+wait-offset,cost,use,p)-expose(size,cost,bp,p);
        if(p.shield&&p.cap<0)assert(added<=0);
        if(p.shield==2&&p.cap<0)assert(!added);
        L positive=max(0LL,added),negative=max(0LL,-added);
        bool first=positive>0&&!exposed;
        exposed=exposed||positive>0;
        int flags[]={1,r.complete,r.mono,r.usual};
        for(int gi=0;gi<(split?4:1);gi++)if(flags[gi]){
            auto &z=totals[gi];
            z.n++;z.output+=r.out;z.low+=bp;z.test+=use;z.selected+=eligible;
            z.done+=ended;z.cancel+=cut;z.src+=local;z.src0+=base;
            z.more+=use&&!bp;z.more_work+=use&&!bp?local:0;
            z.raw+=size;z.wire+=sent;z.gross+=full-sent;z.repay+=extra;
            z.repay_n+=extra>0;z.maxrepay=max(z.maxrepay,extra);
            z.inflight+=cut?sent:0;
            z.loss+=cut?sent-(v-hm):0;
            z.delay+=positive;z.accel+=negative;z.delay_n+=positive>0;z.assoc+=first;
            z.m1+=positive>p.rate*40;z.m5+=positive>p.rate*200;z.maxwait=max(z.maxwait,positive);
            z.trial+=local<cost&&use?local:0;
            z.overflow+=(!ended&&use&&p.cap>=0&&local==p.cap&&full+wait-offset>L(p.cap)*p.rate);
            z.extra_hits+=use&&!bp&&!cut;z.chasing+=extra&&cut;z.transfer+=sent>0;
            z.over1+=extra>p.rate*40;z.sessions+=r.j==1;
            z.reads+=double(local)*r.W;z.reads_ref+=double(base)*r.W;
            z.stepsq+=double(local)*(local-1)/2;z.stepsq_ref+=double(base)*(base-1)/2;
            if(restore){z.rescue++;z.rescue_w+=r.W;z.hold_work+=L(r.W)*offset;}
        }
        last=cost;lastnew=r.W-hp;lastpct=int(lastnew*100/r.W);lastw=r.W;
        recent=bp?1:recent+1;idx0++;deficit=(deficit+lastpct)/2;
    }
    for(int gi=0;gi<(split?4:1);gi++){
        auto& z=totals[gi];
        assert(z.raw-z.wire==z.gross-z.repay);
        if(!p.drop&&p.unit==1&&p.F==0)assert(z.raw>=z.wire);
        emit(out,lab,wk,gi,p,z);
    }
}


int main(int ac,char**v){
    assert(ac>=3);
    string root=v[1],pick=ac>=4?v[3]:"all";
    ofstream out(v[2]);assert(out);
    out<<"sample,week,group,rate,F,unit,chunk,hand,cap,H,kind,arg,front,drop,n,output,low,test,selected,done,cancel,src0,src,more,more_work,raw,wire,gross,repay,repay_n,maxrepay,inflight,loss,delay,accel,delay_n,assoc,over40,over200,maxwait,trial,overflow,repair,cancel_again,transfer,large_extra,chains,shield,rescue,rescue_context,hold_volume,context,context0,decode_self,decode_self0\n";
    for(string label:{"pilotA","pilotB","diagA","diagB","plan","trim","wekamain","wekasub","free"}){
        bool real=label=="free",weka=label.substr(0,4)=="weka",swe=!real&&!weka;
        if(pick!="all"&&!((real&&pick=="free")||(weka&&pick=="weka")||(swe&&pick=="swe")))continue;
        for(int wk=real?1:0;wk<=(real?16:0);wk++){
            ChainData data;data.open(root,label,wk);
            vector<int> check(data.keys);
            for(auto &e:data.x){
                assert(e.W-e.fresh==best(e,check));
                storeP(e,check,e.W);
            }
            vector<T> all;
            for(int rate:{32,128,512,2048,153,763})for(int h:{50,85,95})for(int f:{0,3144})for(int unit:{1,2048}){
                if(!swe && (rate==153||rate==763||unit>1))continue;
                if(swe && unit>1&&!f)continue;
                if((unit>1||f>0)&&(h==95||rate==2048))continue;
                if(!swe && f && (h>50||rate!=128))continue;
                int c=unit>1?2048:weka?64:real?16:1;
                T base{rate,f,unit,c,0,-1,h,"sync",0};
                auto push=[&](T b,bool ext=false){
                    for(string name:{"sync","P","all","reset","repeat","limit"}){
                        T p=b;p.kind=name;
                        p.arg=name=="repeat"?2:name=="limit"?40*rate:0;
                        all.push_back(p);
                    }
                    if(!ext)return;
                    if(b.rate==128){
                        for(int m:{2,3,4,8,16,32,64}){
                            T p=b;p.kind="within";p.arg=m;all.push_back(p);
                            p.kind="depth";all.push_back(p);}
                        for(int m:{5120,10240,20480,40960,65536,81920,102400,131072,196608,262144,524288}){
                            T p=b;p.kind="prevnew";p.arg=m;all.push_back(p);}
                        for(int m:{1,5,10,20,30,40,50,60,70,80,85,90,95,98,99}){
                            T p=b;p.arg=m;
                            for(string z:{"ema","changed","ratio","keep"}){p.kind=z;all.push_back(p);}
                            if(m!=50){p.kind="prevshare";all.push_back(p);}}
                        for(int m:{4,16,64,256,512,1024,2048,4096}){T p=b;p.kind="endpoints";p.arg=m;all.push_back(p);}
                    }
                    for(int m:{3,4,8}){T p=b;p.kind="repeat";p.arg=m;all.push_back(p);}
                    for(int m:{5,10,20,30,40}){T p=b;p.kind="hit";p.arg=m;all.push_back(p);}
                    for(int m:{4096,16384,32768,65536,98304,131072,163840,196608,262144,524288}){
                        T p=b;p.kind="bytes";p.arg=m;all.push_back(p);}
                    for(int m:{0,32,64,128,256,512,1024,2048,4096}){
                        T p=b;p.kind="previous";p.arg=m;all.push_back(p);}
                    for(int m:{64,128,256,512,1024,2048,4096,8192,16384,65536}){
                        T p=b;p.kind="weighted";p.arg=m;all.push_back(p);}
                    for(int m:{2,8,16,80,160,320,640,1280,2560,5120}){
                        T p=b;p.kind="limit";p.arg=m*b.rate;all.push_back(p);}
                    for(int m:{8,32,64,128,256,512}){
                        T p=b;p.kind="probation";p.arg=m;all.push_back(p);}
                };
                bool detailed=!f && h==50 && (rate==128||rate==512||rate==32);
                push(base,detailed);
                if((detailed||(h==50&&f&&rate==128))){
                    for(int cap:{64,256,1024}){
                        T t=base;t.cap=cap;push(t);
                    }
                    T t=base;t.chunk=2048;t.hand=2;push(t);
                    t=base;t.drop=true;push(t);
                    if(f>0){t=base;t.front=true;push(t);}
                }
            }
            vector<T> extra;
            for(auto d:all){
                if(d.kind=="sync"||d.kind=="P"||d.kind=="probation"||d.drop||d.front||d.hand>0)continue;
                if(d.H>50&&d.rate!=128)continue;
                bool basic=d.kind=="reset"||d.kind=="all"||(d.kind=="repeat"&&d.arg==2);
                if(!basic&&!(d.rate==128&&d.F==0&&d.cap==-1&&d.H==50))continue;
                for(int h:{1,2}){
                    if(!basic&&h==1)continue;
                    T t=d;t.shield=h;extra.push_back(t);
                }
            }
            all.insert(all.end(),extra.begin(),extra.end());
            for(auto p:all){
                bool split=real&&p.H==50&&p.rate==128&&p.cap==-1&&!p.front&&!p.drop&&p.hand==0&&
                    (p.kind=="sync"||p.kind=="all"||p.kind=="P"||p.kind=="reset"||p.kind=="repeat"||p.kind=="limit");
                run(data,p,label,wk,out,split);
            }
            out.flush();cout<<label<<" "<<wk<<" "<<data.x.size()<<" rows "<<all.size()<<" settings"<<endl;
        }
    }
    return 0;
}
