// Research kernel. Caller supplies checked arrays, see studies/reopen/stream.
#include <array>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
using namespace std;
namespace {
using G=array<int,3>;
struct Pairs {
    int mask[29]{}, sign[57][256]{};
    Pairs(){
        int j=0;
        for(int a=0;a<8;++a)for(int b=a+1;b<8;++b){
            mask[++j]=(1<<a)|(1<<b);
            for(int x=0;x<256;++x){
                int h=1-2*(((x>>a)^(x>>b))&1);
                sign[28+j][x]=h;sign[28-j][x]=-h;
            }
        }
    }
} const pairs;
int code(const G& g,int x,int r){
    return (pairs.sign[g[0]+28][x]>0)+2*(pairs.sign[g[1]+28][x]>0)
          +4*(pairs.sign[g[2]+28][x]>0)+8*(r>0);
}
G fit(const array<int,29>& m){
    G g{};int used=0;
    for(int& j:g){
        int b=-1;
        for(int i=1;i<=28;i++)if(!(used&pairs.mask[i])&&abs(m[i])>b)
            b=abs(m[i]),j=m[i]<0?-i:i;
        used|=pairs.mask[abs(j)];
    }
    return g;
}
bool same(const G& a,const G& b){
    return a[0]==b[0]&&((a[1]==b[1]&&a[2]==b[2])||(a[1]==b[2]&&a[2]==b[1]));
}
enum Policy {FIXED,ROLL,HARD,LOCAL,OPEN,MIX};
struct Candidate { G g; int w; int born; int source; };
struct Report {int id,x,r,d;};
struct State {
    G g,home;
    int n=0,reason=0;
    vector<Candidate> bank;
    int ring[32]{},target[32]{};
    array<int,29> sum{};
    void add(G a,int src){
        if(same(a,g))return;
        for(auto& c:bank)if(same(a,c.g))return;
        bank.push_back({a,0,n,src});
    }
    void reset(int mode){
        bank.clear();
        if(mode<=ROLL)return;
        add(home,1);
        for(int j=mode==HARD?2:0;j<3;++j){
            int used=pairs.mask[abs(g[(j+1)%3])]|pairs.mask[abs(g[(j+2)%3])];
            for(int i=1;i<=28;i++)if(!(used&pairs.mask[i])){
                G a=g;a[j]=i;add(a,2);a[j]=-i;add(a,2);
            }
        }
        if(mode!=HARD)for(int j:{1,2}){
            G a=g;swap(a[0],a[j]);add(a,3);
        }
    }
    void release(int x,int r,int y,int mode,int threshold,const int* logp){
        int k=n++%32;
        if(mode>=HARD){
            int base=logp[code(g,x,r)];
            int best=-1;Candidate chosen{};
            for(auto& c:bank){
                c.w=max(0,c.w+logp[code(c.g,x,r)]-base);
                int excess=c.w-(c.source==1?threshold*3/5:threshold);
                if(excess>best)best=excess,chosen=c;
            }
            if(best>=0){
                g=chosen.g;reason=chosen.source;reset(mode);
            }
        }
        if(mode!=ROLL&&mode<OPEN)return;
        for(int i=1;i<=28;i++){
            auto& s=pairs.sign[i+28];
            sum[i]+=s[x]*y-s[ring[k]]*target[k];
        }
        ring[k]=x;target[k]=y;
        if(n>=32&&n%4==0){
            G proposal=fit(sum);
            if(mode==ROLL)g=proposal;
            else{
                bank.erase(remove_if(bank.begin(),bank.end(),[&](const Candidate& c){
                    return c.source==4 && n-c.born>=32;
                }),bank.end());
                add(proposal,4); // eligible only on a subsequent report
            }
        }
    }
};
}
// Inputs x consist of a cell, a fair auxiliary sign and a signed permutation.
// No outcome from within the delay can reach the current decision.
extern "C" void challenge(const int* init,int regions,const int* ix,const int8_t* rows,
        const int8_t* truth,int paths,int ticks,int mode,int threshold,
        const int* logp,uint32_t* out){
    double mu[16]{},weight[111]{};
    if(mode==MIX){
        for(int i=0;i<16;i++)mu[i]=exp(1.e-6*logp[16+i])-exp(1.e-6*logp[i]);
        for(int i=0;i<=110;i++)weight[i]=exp(.1*i-5.);
    }
    for(int p=0;p<paths;++p){
        vector<State> ss(regions);
        for(int i=0;i<regions;++i){
            auto& s=ss[i];copy_n(init+i*3,3,s.g.begin());s.home=s.g;s.reset(mode);
        }
        Report queue[2];
        for(int t=0;t<ticks;++t){
            int k=p*ticks+t;
            auto& e=queue[t%2];
            if(t>=2&&mode!=FIXED){
                bool correct=truth[k-2]==e.d;
                int y=correct?e.d:-e.d;
                ss[e.id].release(e.x,e.r,y,mode,threshold,logp+16*(y>0));
            }
            auto row=rows+k*10;
            int id=ix[int(row[0])],r=row[1],x=0;
            for(int i=2;i<10;i++)if(row[i]>0)x|=1<<(row[i]-1);
            auto& s=ss[id];auto& g=s.g;
            int c=code(g,x,r),d=logp[c+16]>=logp[c]?1:-1;
            int original=d;
            if(mode==MIX){
                double mean=mu[c];
                for(const auto& a:s.bank)
                    mean+=weight[min(110,a.w/100000)]*mu[code(a.g,x,r)];
                d=mean>=0?1:-1;
            }
            e={id,x,r,d};
            out[k]=(d>0)|((28+g[0])<<1)|((28+g[1])<<7)|((28+g[2])<<13)|(s.reason<<19)|((d!=original)<<22);
        }
    }
}
