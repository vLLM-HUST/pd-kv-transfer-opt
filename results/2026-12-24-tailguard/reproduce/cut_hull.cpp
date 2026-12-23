// Two-site reference envelope on causal prefixes. OFFLINE oracle, not a serving policy.
// g++ -O3 -std=c++17 cut_hull.cpp -o cut_hull
// cut_hull SCRATCH (writes derived binary histograms to SCRATCH/relay, never exports token IDs)
// Reuse existing readers. The earlier analysis itself is not called.
#define main previous_counter_main
#include "relay_progress.cpp"
#undef main
#include <map>
#include <array>
#include <utility>
#include <random>
#include <limits>
using namespace std;

int meet(const R& a,const R& b){
    int h=0;
    for(int j=0;j<min(a.n,b.n);j++){
        auto x=a.path[j],y=b.path[j];
        if(x.key!=y.key)break;
        h+=min(x.n,y.n);
        if(x.n!=y.n)break;
    }
    return h;
}
bool earlier(const R& a,const R& b){
    for(int j=0;j<min(a.n,b.n);j++){
        auto x=a.path[j],y=b.path[j];
        if(x.key!=y.key)return x.key<y.key;
        if(x.n!=y.n)return x.n<y.n;
    }
    return a.n==b.n ? a.j<b.j : a.n<b.n;
}
struct Node {
    int depth,parent,leaf;
    vector<int> children;
    bool warm=false;
    L w=0;
    Node(int d,int p,int i=-1):depth(d),parent(p),leaf(i){}
};
struct Piece{
    L cost=0, gain=0;
    Piece& operator+=(const Piece &p){cost+=p.cost;gain+=p.gain;return *this;}
};
bool desc(const Piece& p,const Piece& q){
    // No float ordering. A segment, and every aggregate cross product here, fits in 128 bits.
    auto a=(__int128)p.gain*q.cost,b=(__int128)q.gain*p.cost;
    if(a!=b)return a>b;
    return p.cost<q.cost;
}
using Hull=vector<Piece>;
Hull sorted_hull(Hull q){
    sort(q.begin(),q.end(),desc);
    return q;
}
struct Tree {
    const R *rows;
    int n;
    vector<Node> nodes;
    vector<int> order;
    L work=0, output=0, cnt=0, area=0;
    Tree(const R* data,int num):rows(data),n(num){
        vector<int> idx(n);iota(idx.begin(),idx.end(),0);
        sort(idx.begin(),idx.end(),[&](int i,int j){return earlier(rows[i],rows[j]);});
        nodes.reserve(3*n+1);nodes.emplace_back(0,-1);
        vector<int> stack={0};
        auto add=[&](int p,int h,int i=-1){
            int id=nodes.size();
            nodes.emplace_back(h,p,i);nodes[p].children.push_back(id);return id;
        };
        for(int k=0;k<n;k++){
            int i=idx[k];auto& r=rows[i];assert(r.j==i && r.seq==rows[0].seq);
            int l=k ? meet(rows[idx[k-1]],r) : 0;
            while(nodes[stack.back()].depth>l)stack.pop_back();
            if(nodes[stack.back()].depth<l){
                int p=stack.back(),z=nodes[p].children.back();nodes[p].children.pop_back();
                int u=add(p,l);stack.push_back(u);
                nodes[u].children.push_back(z);nodes[z].parent=u;
            }
            if(r.W>l){int u=add(stack.back(),r.W);stack.push_back(u);}
            add(stack.back(),r.W,i);
            if(i){
                assert(r.out>0);
                work+=r.fresh;output+=r.out;cnt++;
                area+=L(r.fresh)*(2LL*r.W-r.fresh+1)/2;
            }
        }
        order.push_back(0);
        for(int i=0;i<int(order.size());i++)for(int x:nodes[order[i]].children)order.push_back(x);
        reverse(order.begin(),order.end());
        L sum=0,zone=0;
        for(int u:order){
            Node& v=nodes[u];
            v.warm=v.leaf==0;
            for(int j:v.children)v.warm=v.warm||nodes[j].warm;
            if(v.warm||!u)continue;
            int lo=nodes[v.parent].depth;
            v.w=v.depth-lo;
            assert(v.w>=0);sum+=v.w;
            zone+=v.w*(v.depth+lo+1LL)/2;
        }
        assert(sum==work&&zone==area&&int(order.size())==int(nodes.size()));
    }
    // Concave upper hull. The child sets are independent. Shared incoming edge w is
    // removed from the home site's responsibility only when all descendants leave.
    // In optional duplicate-penalty modes, a partly used subtree consumes both sides.
    // Deduct p*w on its first nonzero point and return (p+1)*w on its last point.
    Hull hull(int bonus,int penalty=0,bool pairs=false){
        vector<Hull> q(nodes.size());
        for(int u:order){
            auto& v=nodes[u];auto& a=q[u];
            if(v.leaf>0)a.push_back({rows[v.leaf].out,bonus});
            if(!v.children.empty()){
                int big=v.children.front();
                for(int j:v.children)if(q[j].size()>q[big].size())big=j;
                a.swap(q[big]);
                bool multi=false;
                for(int j:v.children)if(j!=big&&!q[j].empty()){
                    a.insert(a.end(),q[j].begin(),q[j].end());multi=true;
                    Hull().swap(q[j]);
                }
                if(multi)sort(a.begin(),a.end(),desc);
            }
            if(!v.w)continue;
            assert(!a.empty());
            L w=v.w;
            if(pairs)w=w*(v.depth+nodes[v.parent].depth+1LL)/2;
            a.front().gain-=penalty*w;
            a.back().gain+=(penalty+1)*w;
            // PAVA in decreasing slope order, with at most the two endpoints changed.
            if(penalty){
                int t=0;
                for(int j=0;j<(int)a.size();j++){
                    a[t++]=a[j];
                    while(t>=2&&desc(a[t-1],a[t-2])){a[t-2]+=a[t-1];t--;}
                }
                a.resize(t);
            }else{
                while(a.size()>1&&desc(a.back(),a[a.size()-2])){
                    auto x=a.back();a.pop_back();a.back()+=x;
                }
            }
        }
        auto& a=q[0];L g=0,c=0;
        for(int i=0;i<int(a.size());i++){
            auto z=a[i];assert(z.cost>0&&z.gain>=0);
            c+=z.cost;g+=z.gain;
            if(i)assert((__int128)a[i-1].gain*z.cost>=(__int128)z.gain*a[i-1].cost);
        }
        assert(c==output&&g==(pairs?area:work)+cnt*bonus);
        return move(q[0]);
    }

    // Independent check: for each price choose the better of taking the entire
    // subtree and choosing freely from its children, or pay for using it twice.
    L price(L den,L num,int bonus=0,int pen=0,bool pairs=false)const{
        struct A{L best=0,all=0;};
        vector<A>x(nodes.size());
        for(int u:order){
            auto &v=nodes[u];auto &a=x[u];
            if(v.leaf>0)a.all=a.best=bonus*den-num*rows[v.leaf].out;
            for(auto j:v.children){a.best+=x[j].best;a.all+=x[j].all;}
            L w=v.w;
            if(w&&pairs)w=w*(v.depth+nodes[v.parent].depth+1LL)/2;
            a.all+=den*w;
            a.best=max(0LL,max(a.all,a.best-pen*w*den));
        }
        return x[0].best;
    }
};
L value(const Hull& a,L den,L price){
    L v=0;
    for(auto p:a)v+=max(0LL,p.gain*den-p.cost*price);
    return v;
}

// Enumerate every request bipartition from the raw paths for small chains.
// Compute the union of complete runs separately on each side, without tree nodes.
void exhaustive(const Tree& t,const Hull& a,int bonus,int pen,bool pairs){
    int n=t.n;assert(n<=11);
    for(L price:{0,1,7,30,125,3144,32768,200000,10000000}){
        L bestReward=0;
        for(int mask=0;mask<(1<<(n-1));mask++){
            L h=0,far=0,paid=0,extra=0;
            for(int i=1;i<n;i++){
                bool b=(mask>>(i-1))&1;
                auto&r=t.rows[i];
                int l=meet(t.rows[0],r);
                for(int j=1;j<i;j++)if(bool((mask>>(j-1))&1)==b)l=max(l,meet(t.rows[j],r));
                L w=r.W-l;
                if(pairs)w=w*(L(r.W)+l+1)/2;
                if(b){far+=w;paid+=r.out;extra+=bonus;}else h+=w;
            }
            L g=pairs?t.area:t.work;
            bestReward=max(bestReward,3*(g-h+extra-pen*(h+far-g))-price*paid);
        }
        assert(bestReward==value(a,3,price));
    }
}

struct Write {
    // All arrays are scratch, 6 x int64, aggregate masks on complete segments only.
    ofstream f;
    L count=0;
    Write(string base):f(base,ios::binary){assert(f);}
    void emit(int week,int cat,int mode,L cost,L gain,int id){
        L a[]={week,cat,mode,cost,gain,id};
        f.write((char*)a,48);count++;
    }
};
void runSet(string path,string tag){
    Write dst(path+"/relay/"+tag+".hull");
    L units=0,tests=0,chains=0,brute=0;
    int lim=tag=="free"?16:1;
    for(int wk=1;wk<=lim;wk++){
        ChainData d;d.open(path,tag,wk);
        for(int h=0,r;h<int(d.x.size());h=r){
            r=h+1;while(r<int(d.x.size())&&d.x[h].seq==d.x[r].seq)r++;
            if(r==h+1)continue;
            Tree t(&d.x[h],r-h);
            auto &a=d.x[h];int cat=a.mono+2*a.complete+4*a.usual;
            int id=chains++;
            units+=t.cnt;
            for(int mode=0;mode<5;mode++){
                int bonus=mode==1?3144:0;
                int penalty=mode==2?1:mode==3?4:0;
                bool pairs=mode==4;
                auto pieces=t.hull(bonus,penalty,pairs);
                for(auto it:pieces)dst.emit(wk,cat,mode,it.cost,it.gain,id);
                for(L price:{3,17,85,2003,8193}){
                    assert(value(pieces,7,price)==t.price(7,price,bonus,penalty,pairs));
                    tests++;
                }
                if(t.n<=11 && brute<400){
                    exhaustive(t,pieces,bonus,penalty,pairs);brute++;
                }
            }
            dst.emit(wk,cat,5,t.output,t.work,id);
            for(int j=h+1;j<r;j++)dst.emit(wk,cat,6,d.x[j].out,d.x[j].fresh,id);
        }
        if(lim>1)cout<<tag<<" week "<<wk<<" turns "<<units<<" total"<<endl;
    }
    dst.f.flush();assert(dst.f);
    cout<<tag<<" "<<chains<<" segments, "<<units<<" continuations, "
        <<tests<<" scalar checks and "<<brute<<" full bipartition checks, "<<dst.count<<" rows"<<endl;
}
int main(int ac,char**v){
    assert(ac>=2);
    if(ac>=3)for(int j=2;j<ac;j++)runSet(v[1],v[j]);
    else for(string tag:{"pilotA","pilotB","diagA","diagB","plan","trim","valid","validTrim","validClean","wekamain","wekasub","free"})runSet(v[1],tag);
}
