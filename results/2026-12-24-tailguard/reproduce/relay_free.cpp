// Policy sensitivity with identity-free, 16-token prefix chains.
// Build: g++ -O3 -std=c++17 relay_free.cpp -o relay_free
// Run: relay_free REDUCED/mirror OUT/relay_free.csv
#define TG_NO_MAIN
#include "mirror.cpp"
#include <array>
struct More { int j,w,fresh,out,complete,user,last,mut; };
struct Stats {
    L cont=0,out=0,base=0,trial=0,rld=0,done=0,skipped=0,shift=0,shift_tok=0;
    L skipped_new=0,paid=0,never=0,last=0,lagged=0,chain=0,self=0;
    L exceeded=0,comp=0,maxrun=0,sessions=0,maxgap=0,longest=0,mores=0;
    L anchors=0,extraT=0,st_orphan=0;
};
int readA(const Entry& r,const vector<int>& mem){
    int h=0;
    for(auto [i,n]:r.path){h+=min(n,mem[i]);if(mem[i]<n)break;}
    return 16*h;
}
void publish(const Entry& r,vector<int>& mem){
    for(auto [i,n]:r.path)mem[i]=max(mem[i],n);
}
struct P {int h;string method;int cap;int sync;};
void report(ostream &f,int wk,const P& p,int block,int g,const Stats& a){
    f<<wk<<','<<p.h<<','<<p.method<<','<<p.cap<<','<<p.sync<<','<<block<<','<<g<<','
     <<a.cont<<','<<a.out<<','<<a.base<<','<<a.trial<<','<<a.rld<<','<<a.done<<','<<a.skipped<<','
     <<a.shift<<','<<a.shift_tok<<','<<a.skipped_new<<','<<a.paid<<','<<a.never<<','<<a.last<<','
     <<a.lagged<<','<<a.chain<<','<<a.maxrun<<','<<a.sessions<<','<<a.exceeded<<','<<a.comp<<','
     <<a.maxgap<<','<<a.longest<<','<<a.mores<<','<<a.anchors<<','<<a.extraT<<','<<a.st_orphan<<'\n';
}
#ifndef RELAY_LIB
int main(int ac,char**v){
    assert(ac>=3);
    ofstream dest(v[2]);assert(dest);
    dest<<"week,H,by,cap,period,block,group,n,output,new,attempt,src_tokens,src_done,skip,extra_attempt,extra_tokens,gross,recoup,never,terminal,lagged,chains,maxrun,chains_total,overflow,trial_tokens,max_repay,max_extra_tokens,extra_chains,anchored,extra_turns,early_lag\n";
    for(int wk=1;wk<=16;wk++){
        ostringstream num;num<<setw(2)<<setfill('0')<<wk;
        Data d;d.load(string(v[1])+"/"+num.str()+".bin");
        ifstream in(string(v[1])+"/out"+num.str()+".bin",ios::binary);
        vector<More> side(d.x.size());
        in.read((char*)side.data(),sizeof(More)*side.size());assert(in && in.peek()==EOF);
        vector<int> later(d.x.size()),seen(d.keys);
        for(int i=int(d.x.size())-1;i>=0;i--){
            auto &r=d.x[i];auto &m=side[i];
            assert(r.j==m.j && r.W==m.w && r.d==m.fresh && m.out>=1);
            later[i]=readA(r,seen);
            if(m.last)assert(later[i]==0);
            publish(r,seen);
        }
        // Uncapped and capped trials. "p" uses the always-current source;
        // "md" uses the actually updated replica on the other side.
        vector<P> grid;
        for(int h:{25,50,70,80,85,90,95,98}){
            for(int c:{-1,64,128,256,512,1024}){
                if(c>0 && h!=50 && h!=85 && h!=95)continue;
                grid.push_back({h,"p",c,0});
                for(int k:{0,2,4})grid.push_back({h,"md",c,k});
            }
        }
        for(int block:{16,2048})for(auto p:grid){
            if(block>16 && p.h!=50 && p.h!=85) continue;
            fill(seen.begin(),seen.end(),0);
            array<Stats,5>a{};
            L streak=0,over=0,extra=0,attempts=0;
            for(int i=0;i<(int)d.x.size();i++){
                const auto&r=d.x[i];auto m=side[i];
                if(!r.j){publish(r,seen);streak=over=extra=attempts=0;continue;}
                int main=readA(r,seen),src=r.W-r.d;assert(main<=src);
                // A coarser score changes only the route decision. Transfer
                // accounting ALWAYS uses actual block granularity 16.
                bool bp=L(src/block*block)*100<L(r.W)*p.h;
                bool bm=L(main/block*block)*100<L(r.W)*p.h;
                bool test=p.method=="p"?bp:bm;
                int cost=m.out-1;
                L paid=test?(p.cap<0?cost:min(cost,p.cap)):0;
                bool done=test && paid==cost;
                bool sync=done && p.sync && (streak+1>=p.sync);
                bool skip=done&&!sync;
                bool changed=test&&!bp;
                if(changed){over+=paid;extra++;}
                attempts+=test;
                int recover=skip?0:src-main;
                // The first occurrence of a block is charged once. Of those
                // newly occurring now, which never appear in a later input?
                int del=skip?max(0,r.W-max(src,later[i])):0;
                assert(del<=r.d);
                if(!skip)publish(r,seen);
                streak=skip?streak+1:0;
                int group[]={1,m.complete,r.mono,r.typical,(int)!r.mono};
                for(int j=0;j<5;j++)if(group[j]){
                    auto &z=a[j];
                    z.cont++;z.out+=m.out;z.base+=r.d;z.trial+=test;z.rld+=paid;z.done+=done;z.skipped+=skip;
                    z.shift+=changed;z.shift_tok+=changed?paid:0;z.skipped_new+=skip?r.d:0;z.paid+=recover;
                    z.never+=del;z.last+=m.last?del:0;z.lagged+=(main<src);
                    z.maxrun=max(z.maxrun,streak);z.maxgap=max(z.maxgap,L(recover));
                    z.exceeded+=test&&!done;z.comp+=test&&!done?paid:0;z.anchors+=sync;
                    if(skip&&main<src)z.st_orphan++;
                    if(m.last){z.sessions++;z.chain+=attempts>0;z.longest=max(z.longest,over);z.mores+=extra>0;z.extraT=max(z.extraT,extra);}
                }
            }
            for(int g=0;g<5;g++){
                auto &z=a[g];
                assert(z.skipped_new>=z.paid+z.never && z.never>=z.last);
                assert(z.anchors+z.skipped==z.done && z.trial==z.exceeded+z.done);
                report(dest,wk,p,block,g,z);
            }
        }
        dest.flush();cout<<"week "<<wk<<" "<<d.x.size()<<" rows"<<endl;
    }
    return 0;
}
#endif
