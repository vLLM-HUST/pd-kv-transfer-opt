// Reduces stream to scratch. For each request, derive ONLY the LCP with any
// future request, the immediate next, and max over the next eight. Outcome
// labels for post-hoc verification. No access from routing procedures.
#define RELAY_LIB
#include "relay_free.cpp"
int main(int ac,char**v){
    assert(ac==3);
    ofstream out(v[2],ios::binary);assert(out);
    for(int wk=1;wk<=16;wk++){
        ostringstream num;num<<setw(2)<<setfill('0')<<wk;
        Data d;d.load(string(v[1])+"/"+num.str()+".bin");
        vector<int> far(d.x.size()),seen(d.keys);
        for(int i=int(d.x.size())-1;i>=0;--i){
            auto &r=d.x[i];
            far[i]=readA(r,seen);publish(r,seen);
        }
        L hashes=0;
        for(int i=0;i<(int)d.x.size();i++){
            auto &r=d.x[i];int next=0,soon=0;
            bool check=(r.W-r.d)*2<r.W || i%29==4;
            int later=0;
            for(int j=i+1;j<(int)d.x.size()&&d.x[j].seg==r.seg;j++){
                if(!check&&j>i+8)break;
                int overlap=common(r,d.x[j]);
                if(j==i+1)next=overlap;
                if(j<=i+8)soon=max(soon,overlap);
                later=max(later,overlap);hashes++;
            }
            if(check)assert(later==far[i]);
            assert(next<=soon && soon<=far[i] && far[i]<=r.W);
            L ms=r.end-r.start;
            L idle=(i+1<(int)d.x.size()&&d.x[i+1].seg==r.seg)?d.x[i+1].start-r.end:-1;
            assert(ms>=0&&ms<2147483647LL&&idle>=-1&&idle<2147483647LL);
            int vals[]={wk,r.j,r.W,r.d,next,soon,far[i],int(ms),int(idle)};
            out.write((char*)vals,sizeof(vals));
        }
        cout<<wk<<" "<<hashes<<endl;
    }
    return 0;
}
