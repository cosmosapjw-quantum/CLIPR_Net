// Compiled online stage for eight labeled signs. No torch or hidden data in State.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
using namespace std;
using Graph=array<int,3>; // signed, 1-based upper triangle
using Stats=array<int,28>;
enum {FROZEN,ROLLING,ERROR,TOP,RANDOM,SELECT,FULL,DENSE,INFO,CYCLE};
enum {ACTIVE,FIT,VALIDATE};
struct Pairs{
    int i[29]{},j[29]{},mask[29]{};
    Pairs(){
        int k=0;
        for(int a=0;a<8;a++)for(int b=a+1;b<8;b++){
            i[++k]=a; j[k]=b; mask[k]=(1<<a)|(1<<b);
        }
    }
    int vote(int e,int x)const{
        int a=abs(e);
        return (1-2*(((x>>i[a])^(x>>j[a]))&1))*(e>0?1:-1);
    }
    Graph fit(const Stats& s)const{
        Graph g; int used=0;
        for(int& e:g){
            int best=-1;
            for(int k=1;k<=28;k++)if(!(used&mask[k]) && abs(s[k-1])>best)
                best=abs(s[k-1]),e=s[k-1]<0?-k:k;
            used|=mask[abs(e)];
        }
        return g;
    }
    int predict(const Graph& g,int x)const{
        return vote(g[0],x)+vote(g[1],x)+vote(g[2],x)>0?1:-1;
    }
}const edges;
struct Event{
    int region,epoch,d,channel,x; // x=0 outside fit/rolling modes
};
struct State{
    Graph g,proposal;
    int epoch=0,phase=ACTIVE,n=0,suspect=0,disc=0,wins=0,count=0;
    bool fallback=false,dense=false;
    double score[3]{};
    Stats m{};
    unsigned char ring[192]{};
    signed char targets[192]{};
    array<int,6> freeEdges{};
    // Break numerical ties by old slot order. Equivalent likelihood tables
    // constructed using different summation orders can differ by a few ulps.
    static constexpr double tol=1e-11;
    double peakScore()const{return max(score[0],max(score[1],score[2]));}
    int leader()const{
        double cut=peakScore()-tol;
        return score[0]>=cut?0:(score[1]>=cut?1:2);
    }
    void next(int p){
        phase=p;epoch++;n=disc=wins=0;
        fill_n(score,3,0.);
    }
    void start(bool direct){
        suspect=leader();
        dense=direct||fallback;
        next(FIT);
        m.fill(0);weights.fill(1./12);turns=0;
        if(!dense){
            int used=0,k=0;
            for(int i=0;i<3;i++) if(i!=suspect) used|=edges.mask[abs(g[i])];
            for(int e=1;e<=28;e++)if(!(used&edges.mask[e]))freeEdges[k++]=e;
        }
    }
    void quit(bool adopt){
        if(adopt) g=proposal;
        fallback=!adopt;
        next(ACTIVE);
    }
    array<double,12> weights;
    int turns=0;
    int acquire(int x,int mode){
        if(edges.vote(g[(suspect+1)%3],x)==edges.vote(g[(suspect+2)%3],x))return 0;
        int j=0;
        if(mode==CYCLE) j=(turns++)%6;
        else{
            auto H=[](double p){return -p*log(p)-(1-p)*log(1-p);};
            const double unit=log(2.)-H(.86);
            double best=-1;
            for(int k=0;k<6;k++){
                double a=weights[k*2],b=weights[k*2+1];
                double v=H(.5+.36*(a-b))-log(2.)+unit*(a+b);
                if(v>best+1e-11)j=k,best=v;
            }
        }
        return edges.vote(freeEdges[j],x)*(j+1);
    }
    void update(int x,int y,int mode,int channel){
        if(!dense&&mode>=INFO){
            if(channel){
                int j=abs(channel)-1;
                double z=(channel>0?.72:-.72)*y,sum=0;
                weights[2*j]*=1+z;
                weights[2*j+1]*=1-z;
                for(double w:weights)sum+=w;
                for(double& w:weights)w/=sum;
            }
        }else if(dense){
            for(int j=1;j<=28;j++) m[j-1]+=edges.vote(j,x)*y;
        }else if(edges.vote(g[(suspect+1)%3],x)!=edges.vote(g[(suspect+2)%3],x)){
            for(int j:freeEdges) m[j-1]+=edges.vote(j,x)*y;
        }
        if(++n==(dense?128:64)){
            if(dense)proposal=edges.fit(m);
            else if(mode>=INFO){
                double peak=*max_element(weights.begin(),weights.end());
                int k=0;while(weights[k]<peak-1e-11)++k;
                proposal=g;
                proposal[suspect]=freeEdges[k/2]*(1-2*(k%2));
            }
            else{
                proposal=g;
                int e=freeEdges[0];
                for(int j:freeEdges) if(abs(m[j-1])>abs(m[e-1]))e=j;
                proposal[suspect]=m[e-1]<0?-e:e;
            }
            if(proposal==g)quit(false);
            else next(VALIDATE);
        }
    }
    void refresh(int x,int y){
        int p=n%192;
        for(int j=1;j<=28;j++)
            m[j-1]+=edges.vote(j,x)*y-edges.vote(j,ring[p])*targets[p];
        ring[p]=x;targets[p]=y;
        if(++n>=192&&n%32==0)g=edges.fit(m);
    }
};

// No record of the current signs enters choice of diagnostic index.
int pick(State& s,int mode,unsigned& seed,const int* best){
    if(mode==TOP) return 0;
    if(mode==RANDOM || (++s.count%8)==0){
        seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;
        return seed%3;
    }
    return best[s.leader()];
}
void release(State& s,const Event& e,int correct,int mode,const double* lr){
    if(s.epoch!=e.epoch)return;
    int y=correct?e.d:-e.d;
    if(mode==ROLLING)s.refresh(e.x,y);
    else if(s.phase==ACTIVE){
        const double* row=lr+(2*e.channel+correct)*3;
        for(int i=0;i<3;i++)s.score[i]=max(0.,s.score[i]+row[i]);
        if(s.peakScore()>=9-State::tol)s.start(mode==ERROR||mode==DENSE);
    }else if(s.phase==FIT)s.update(e.x,y,mode,e.channel);
    else{
        // Only store the proposal on disagreements, without issuing either majority.
        if(e.channel){s.disc++;s.wins+=e.channel==y;}
        if(++s.n==128||s.disc==16)s.quit(s.disc==16&&s.wins>=12);
    }
}
// Caller validates initial disjoint graphs and signed permutations.
// At time t only a label for t-2 may enter the controller.
extern "C" void scan(const int* init,int regions,const int* ix,const int8_t* data,
                     const int8_t* outcome,int paths,int ticks,int mode,
                     const double* lr,const int* best,uint32_t* trace){
    for(int p=0;p<paths;p++){
        vector<State> states(regions);
        for(int j=0;j<regions;j++)copy_n(init+3*j,3,states[j].g.begin());
        Event q[2];unsigned seed=73023+p;
        for(int t=0;t<ticks;t++){
            int k=p*ticks+t;
            Event& e=q[t%2];
            if(t>=2&&mode!=FROZEN){
                int bit=outcome[k-2]==e.d;
                release(states[e.region],e,bit,mode,lr);
            }
            const int8_t* row=data+9*k;
            int id=ix[int(row[0])];
            State& s=states[id];
            bool monitor=mode>=TOP&&s.phase==ACTIVE;
            int j=monitor&&mode!=FULL?pick(s,mode,seed,best):0;
            int x=0;
            for(int u=1;u<=8;u++)if(row[u]>0)x|=1<<(row[u]-1);
            int d,code=0;
            auto& g=s.g;
            if(s.phase==FIT){
                d=edges.vote(g[s.suspect==0?1:0],x);
                if(mode>=INFO&&!s.dense)code=s.acquire(x,mode);
            }
            else{
                int h[]={edges.vote(g[0],x),edges.vote(g[1],x),edges.vote(g[2],x)};
                d=h[0]+h[1]+h[2]>0?1:-1;
                if(s.phase==VALIDATE){
                    int candidate=edges.predict(s.proposal,x);
                    code=candidate==d?0:candidate;
                    d=h[s.suspect==0?1:0];
                }
                else if(monitor){
                    if(mode==FULL)code=7+(h[0]!=d?0:h[1]!=d?1:h[2]!=d?2:3);
                    else code=1+2*j+(d==h[j]);
                }
            }
            e={id,s.epoch,d,code,((s.phase==FIT&&(s.dense||mode<INFO))||mode==ROLLING)?x:0};
            // Common audit sink, never read by the controller.
            trace[k]=uint32_t((d>0)|(s.phase<<1)|((g[0]+28)<<3)|
                     ((g[1]+28)<<9)|((g[2]+28)<<15)|((code+6)<<21)|
                     ((s.suspect)<<26)|((s.dense?1:0)<<28));
        }
    }
}
