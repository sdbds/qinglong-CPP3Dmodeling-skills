#pragma once
#ifndef AVATAR_SUBDIV_HPP
#define AVATAR_SUBDIV_HPP
#if defined(_WIN32)
#  ifdef min
#    undef min
#  endif
#  ifdef max
#    undef max
#  endif
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace avatar {
using std::vector;
using std::string;
using std::sin;
using std::cos;
using std::abs;
constexpr double pi=3.14159265358979323846;
constexpr double tau=2*pi;
struct V {
    double x=0,y=0,z=0;
    V operator+(V b) const {return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b) const {return {x-b.x,y-b.y,z-b.z};}
    V operator*(double f) const {return {x*f,y*f,z*f};}
    V operator/(double f) const {
        if(!std::isfinite(f)||std::abs(f)<=1e-300)return V{};
        double rx=x/f,ry=y/f,rz=z/f;
        if(!std::isfinite(rx)||!std::isfinite(ry)||!std::isfinite(rz))return V{};
        return {rx,ry,rz};
    }
    V& operator+=(V b) {return *this=*this+b;}
};
inline double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
inline V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
inline double mag2(V a){return dot(a,a);}
inline V unit(V a){
    if(!std::isfinite(a.x)||!std::isfinite(a.y)||!std::isfinite(a.z))return V{};
    double maxC=(std::max)({std::abs(a.x),std::abs(a.y),std::abs(a.z)});
    if(maxC<=1e-14)return V{};
    V s{a.x/maxC,a.y/maxC,a.z/maxC};
    double m2=mag2(s);
    if(m2<=1e-27||!std::isfinite(m2))return V{};
    return s*(1.0/std::sqrt(m2));
}
inline double sat(double x){
    if(!std::isfinite(x))return (std::isnan(x)||x<0.0)?0.0:1.0;
    return std::clamp(x,0.,1.);
}
inline double mix(double a,double b,double t){return a+(b-a)*t;}
inline V mix(V a,V b,double t){return a+(b-a)*t;}
inline double sq(double x){return x*x;}
inline double power(double x,double e){return std::copysign(std::pow(abs(x),e),x);}
inline double bell(double x){return std::exp(-x*x);}
using Loop=vector<int>;
using Quad=std::array<int,4>;
using Tri=std::array<int,3>;
using Edge=std::pair<int,int>;
inline Edge edge(int i,int j){return {(std::min)(i,j),(std::max)(i,j)};}
inline uint64_t packEdge(int i,int j){
    uint32_t lo=uint32_t((std::min)(i,j));
    uint32_t hi=uint32_t((std::max)(i,j));
    return (uint64_t(lo)<<32)|uint64_t(hi);
}
inline int at(const Loop& q,int i){
    if(q.empty())throw std::out_of_range("at(Loop): empty loop");
    int n=int(q.size());
    return q[((i%n)+n)%n];
}
using Grid=vector<Loop>;
struct Mesh {
    string name;
    vector<V> p,uv;
    vector<Quad> faces;
    // Semantic face sets follow the cage, never spatial thresholds after smoothing.
    vector<int> group;
    // Optional DeRose-Kass-Truong (SIGGRAPH 1998) semi-sharp crease sharpness (> 0) per undirected edge.
    // Leave empty for zero-overhead standard smooth Catmull-Clark subdivision.
    std::map<Edge,double> creases{};
    void setCrease(int a,int b,double sharpness){
        Edge e=edge(a,b);
        if(sharpness>1e-6)creases[e]=sharpness;
        else creases.erase(e);
    }
    size_t cursor() const {return faces.size();}
    void mark(size_t first,int id){
        if(group.size()!=faces.size())group.resize(faces.size(),0);
        if(first>=group.size())return;
        std::fill(group.begin()+std::ptrdiff_t(first),group.end(),id);
    }
    int num() const {return int(p.size());}
    int add(V v,V tex={}){
        if(uv.size()!=p.size())uv.resize(p.size(),V{});
        p.push_back(v);uv.push_back(tex);return num()-1;
    }
    void quad(int a,int b,int c,int d){
        if(a==b||b==c||c==d||d==a||a==c||b==d){
            throw std::runtime_error(name+" degenerate quad with repeated vertex");
        }
        if(group.size()!=faces.size())group.resize(faces.size(),0);
        faces.push_back({a,b,c,d});
        group.push_back(0);
    }
    template<class F> Loop ring(int n,F make){
        Loop l;
        for(int j=0;j<n;j++)l.push_back(add(make(tau*j/n)));
        return l;
    }
    void strip(const Loop& a,const Loop& b,bool closed=true){
        if(a.size()!=b.size())throw std::runtime_error(name+" loop count mismatch");
        if(a.size()<2)return;
        for(int i=0;i<int(a.size())-!closed;i++)quad(a[i],at(a,i+1),at(b,i+1),b[i]);
    }
    // Choose cyclic correspondence in either orientation; joints share boundary vertices.
    void bridge(const Loop& a,const Loop& b){
        if(a.size()!=b.size())throw std::runtime_error(name+" bridge size "+std::to_string(a.size())+" vs "+std::to_string(b.size()));
        if(a.empty())return;
        const int nv=num();
        for(int idx:a)if(idx<0||idx>=nv)return;
        for(int idx:b)if(idx<0||idx>=nv)return;
        double best=std::numeric_limits<double>::infinity();
        Loop matched(b.size());
        bool found=false;
        for(int sign:{1,-1})for(int i=0;i<int(b.size());i++){
            double cost=0;
            for(int j=0;j<int(a.size());j++)cost+=mag2(p[a[j]]-p[at(b,i+sign*j)]);
            if(std::isfinite(cost)&&(!found||cost<best)){
                best=cost;found=true;
                for(int j=0;j<int(a.size());j++)matched[j]=at(b,i+sign*j);
            }
        }
        if(!found)matched=b;
        strip(a,matched);
    }
    // Fast reverse-winding check for cap()/gridCap() using min/max vertex rejection + sorted packed edges.
    bool detectCapReverseWinding(const Loop& l) const {
        const int n=int(l.size());
        if(n<2||faces.empty())return false;
        int minV=l[0],maxV=l[0];
        vector<std::pair<uint64_t,bool>> loopEdges;
        loopEdges.reserve(size_t(n));
        for(int j=0;j<n;++j){
            int a=l[j],b=l[(j+1)%n];
            minV=(std::min)(minV,a);
            maxV=(std::max)(maxV,a);
            if(a!=b)loopEdges.push_back({packEdge(a,b),a<b});
        }
        if(loopEdges.empty())return false;
        std::sort(loopEdges.begin(),loopEdges.end(),
                  [](const auto& x,const auto& y){return x.first<y.first;});
        for(size_t fi=faces.size();fi-->0;){
            const auto& f=faces[fi];
            if((f[0]<minV||f[0]>maxV)&&(f[1]<minV||f[1]>maxV)&&
               (f[2]<minV||f[2]>maxV)&&(f[3]<minV||f[3]>maxV))continue;
            for(int k=0;k<4;++k){
                int u=f[k],v=f[(k+1)&3];
                if(u==v||u<minV||u>maxV||v<minV||v>maxV)continue;
                uint64_t key=packEdge(u,v);
                auto it=std::lower_bound(loopEdges.begin(),loopEdges.end(),key,
                                         [](const auto& e,uint64_t val){return e.first<val;});
                if(it!=loopEdges.end()&&it->first==key){
                    return (it->second==(u<v));
                }
            }
        }
        return false;
    }
    void cap(const Loop& l){
        if(l.size()<3)return;
        if(l.size()%2)throw std::runtime_error(name+" odd cap");
        const int nv=num();
        for(int idx:l)if(idx<0||idx>=nv)return;
        if(uv.size()!=p.size())uv.resize(p.size(),V{});
        // Match winding to existing faces sharing an edge of l:
        // if an existing face traverses l[j]->l[j+1] in the same direction, reverse cap winding
        // so cap(g.front()) and cap(g.back()) are both manifold-consistent with strip().
        bool reverseWinding=detectCapReverseWinding(l);
        if(l.size()==4){
            if(reverseWinding)quad(l[3],l[2],l[1],l[0]);
            else quad(l[0],l[1],l[2],l[3]);
            return;
        }
        V center{},t{};
        for(int i:l){center+=p[i];t+=uv[i];}
        int c=add(center/double(l.size()),t/double(l.size()));
        if(reverseWinding){
            for(int j=0;j<int(l.size());j+=2)quad(at(l,j+2),at(l,j+1),l[j],c);
        }else{
            for(int j=0;j<int(l.size());j+=2)quad(l[j],at(l,j+1),at(l,j+2),c);
        }
    }
    // Pole-free Coons-patch all-quad dome/cap closure (max vertex valence <= 4, zero star poles!).
    // Works for any even loop l with size >= 4. Optional domeHeight lifts interior points along the
    // outward loop normal; optional nxOverride lets callers pick an exact even grid split (e.g. 8x10 for N=36).
    Loop gridCap(const Loop& l,double domeHeight=0.0,int nxOverride=0){
        Loop interior;
        int n=int(l.size());
        if(n<4)return interior;
        if(n%2)throw std::runtime_error(name+" odd gridCap");
        const int nv=num();
        for(int idx:l)if(idx<0||idx>=nv)return interior;
        if(uv.size()!=p.size())uv.resize(p.size(),V{});
        bool reverseWinding=detectCapReverseWinding(l);
        // Compute Newell normal of l (matching cap winding direction so dome lifts outward).
        V normal{};
        for(int j=0;j<n;j++){
            V a=p[l[j]],b=p[at(l,j+1)];
            normal.x+=(a.y-b.y)*(a.z+b.z);
            normal.y+=(a.z-b.z)*(a.x+b.x);
            normal.z+=(a.x-b.x)*(a.y+b.y);
        }
        normal=unit(normal);
        if(reverseWinding)normal=normal*-1.0;

        if(n==4){
            if(std::isfinite(domeHeight)&&std::abs(domeHeight)>1e-6&&mag2(normal)>1e-12){
                V center{},uvCenter{};
                for(int idx:l){center+=p[idx];uvCenter+=uv[idx];}
                center=center*0.25;
                uvCenter=uvCenter*0.25;
                Loop inner;
                inner.reserve(4);
                for(int j=0;j<4;j++){
                    V pos=mix(center,p[l[j]],0.48)+normal*domeHeight;
                    V tex=mix(uvCenter,uv[l[j]],0.48);
                    int idx=add(pos,tex);
                    inner.push_back(idx);
                    interior.push_back(idx);
                }
                if(reverseWinding){
                    strip(inner,l);
                    quad(inner[3],inner[2],inner[1],inner[0]);
                }else{
                    strip(l,inner);
                    quad(inner[0],inner[1],inner[2],inner[3]);
                }
                return interior;
            }
            if(reverseWinding)quad(l[3],l[2],l[1],l[0]);
            else quad(l[0],l[1],l[2],l[3]);
            return interior;
        }
        int half=n/2;
        int nx=(nxOverride>0&&nxOverride<half)?nxOverride:(std::max)(1,n/4);
        int ny=half-nx;
        if(ny<1){ny=1;nx=half-1;}

        if(n==6&&std::isfinite(domeHeight)&&std::abs(domeHeight)>1e-6&&mag2(normal)>1e-12){
            V center{},uvCenter{};
            for(int idx:l){center+=p[idx];uvCenter+=uv[idx];}
            center=center/6.0;
            uvCenter=uvCenter/6.0;
            Loop inner;
            inner.reserve(6);
            for(int j=0;j<6;j++){
                V pos=mix(center,p[l[j]],0.52)+normal*(0.75*domeHeight);
                V tex=mix(uvCenter,uv[l[j]],0.52);
                int idx=add(pos,tex);
                inner.push_back(idx);
                interior.push_back(idx);
            }
            if(reverseWinding)strip(inner,l);
            else strip(l,inner);
            gridCap(inner,0.0,nxOverride);
            return interior;
        }

        vector<vector<int>> grid(ny+1,vector<int>(nx+1,-1));
        for(int i=0;i<=nx;i++)grid[0][i]=l[i];
        for(int j=1;j<=ny;j++)grid[j][nx]=l[nx+j];
        for(int i=nx-1;i>=0;i--)grid[ny][i]=l[nx+ny+(nx-i)];
        for(int j=ny-1;j>=1;j--)grid[j][0]=l[(2*nx+ny+(ny-j))%n];

        auto coons=[&](const vector<V>& arr,int i,int j){
            double u=double(i)/nx,v=double(j)/ny;
            V c00=arr[grid[0][0]],c10=arr[grid[0][nx]];
            V c01=arr[grid[ny][0]],c11=arr[grid[ny][nx]];
            V bot=arr[grid[0][i]],top=arr[grid[ny][i]];
            V lft=arr[grid[j][0]],rgt=arr[grid[j][nx]];
            return bot*(1.0-v)+top*v+lft*(1.0-u)+rgt*u
                 -(c00*((1.0-u)*(1.0-v))+c10*(u*(1.0-v))+c01*((1.0-u)*v)+c11*(u*v));
        };
        for(int j=1;j<ny;j++){
            double v=double(j)/ny;
            for(int i=1;i<nx;i++){
                double u=double(i)/nx;
                V pos=coons(p,i,j);
                if(std::isfinite(domeHeight)&&std::abs(domeHeight)>1e-6&&mag2(normal)>1e-12){
                    pos+=normal*(domeHeight*std::sin(pi*u)*std::sin(pi*v));
                }
                V t=coons(uv,i,j);
                int idx=add(pos,t);
                grid[j][i]=idx;
                interior.push_back(idx);
            }
        }
        for(int j=0;j<ny;j++){
            for(int i=0;i<nx;i++){
                int a=grid[j][i],b=grid[j][i+1],c=grid[j+1][i+1],d=grid[j+1][i];
                if(reverseWinding)quad(d,c,b,a);
                else quad(a,b,c,d);
            }
        }
        return interior;
    }
    // Zero-T-junction isotropic quad band refinement (splits long/anisotropic quad bands cleanly).
    int splitLongBands(double maxEdgeMm=22.0,double maxAspect=2.2,int maxPasses=4,double minEdgeMm=3.5){
        int totalSplits=0;
        if(faces.empty()||maxPasses<=0)return 0;
        if(std::isnan(maxEdgeMm)||std::isnan(maxAspect)||!std::isfinite(minEdgeMm))return 0;
        if(maxEdgeMm<=0.0||maxAspect<=0.0||minEdgeMm<0.0)return 0;
        const double minE=(std::max)(0.0,minEdgeMm);
        if(group.size()!=faces.size())group.resize(faces.size(),0);
        if(uv.size()!=p.size())uv.resize(p.size(),V{});
        const int nvInit=num();
        for(size_t fi=0;fi<faces.size();++fi){
            const auto& f=faces[fi];
            for(int k=0;k<4;++k){
                if(f[k]<0||f[k]>=nvInit){
                    throw std::out_of_range(name+" face vertex index out of range in splitLongBands()");
                }
                if(f[k]==f[(k+1)&3]){
                    throw std::runtime_error(name+" degenerate collapsed edge in face "+std::to_string(fi)+" in splitLongBands()");
                }
            }
            if(f[0]==f[2]||f[1]==f[3]){
                throw std::runtime_error(name+" degenerate diagonal vertex in face "+std::to_string(fi)+" in splitLongBands()");
            }
        }
        struct BandEdgeRef{uint64_t key;int face;int slot;};
        for(int pass=0;pass<maxPasses;pass++){
            if(faces.size()>size_t((std::numeric_limits<int>::max)())/4)break;
            int nf=int(faces.size());
            // Build flat sorted edge adjacency: packed edge -> (faceIdx, localEdgeDir 0..3)
            vector<BandEdgeRef> he;
            he.reserve(size_t(nf)*4);
            for(int fi=0;fi<nf;fi++){
                const auto& f=faces[fi];
                for(int k=0;k<4;k++)he.push_back({packEdge(f[k],f[(k+1)&3]),fi,k});
            }
            std::sort(he.begin(),he.end(),[](const BandEdgeRef& a,const BandEdgeRef& b){return a.key<b.key;});
            // Precompute per-half-edge neighbor index (-1 boundary, -2 nonmanifold) and dense edge IDs
            vector<std::array<int,4>> nbFace(nf,{-1,-1,-1,-1});
            vector<std::array<int,4>> nbSlot(nf,{-1,-1,-1,-1});
            vector<std::array<int,4>> edgeId(nf,{-1,-1,-1,-1});
            vector<uint64_t> edgeKeys;
            edgeKeys.reserve(he.size()/2+1);
            for(size_t lo=0;lo<he.size();){
                size_t hi=lo+1;
                while(hi<he.size()&&he[hi].key==he[lo].key)++hi;
                const int eid=int(edgeKeys.size());
                edgeKeys.push_back(he[lo].key);
                for(size_t t=lo;t<hi;++t)edgeId[he[t].face][he[t].slot]=eid;
                size_t cnt=hi-lo;
                if(cnt==2){
                    int f0=he[lo].face,s0=he[lo].slot;
                    int f1=he[lo+1].face,s1=he[lo+1].slot;
                    if(f0==f1){
                        nbFace[f0][s0]=-2;nbFace[f1][s1]=-2;
                    }else{
                        nbFace[f0][s0]=f1;nbSlot[f0][s0]=s1;
                        nbFace[f1][s1]=f0;nbSlot[f1][s1]=s0;
                    }
                }else if(cnt>2){
                    for(size_t t=lo;t<hi;++t)nbFace[he[t].face][he[t].slot]=-2;
                }
                lo=hi;
            }
            // A quad band consists of quads linked across opposite edges; each (face, axis) where
            // axis=0 means splitting edges k=0 & k=2 (dividing along edge 0/2 direction),
            // axis=1 means splitting edges k=1 & k=3.
            vector<std::array<bool,2>> visited(nf,{false,false});
            vector<int> splitAxis(nf,-1); // -1 none, 0 split edges 0&2, 1 split edges 1&3, 2 split all 4 edges
            vector<int> faceStamp(nf,0);
            vector<int> faceMask(nf,0);
            int curStamp=0;
            int bandsSplitThisPass=0;
            vector<double> edgeLens;
            for(int fi=0;fi<nf;fi++){
                for(int axis=0;axis<2;axis++){
                    if(visited[fi][axis])continue;
                    vector<std::pair<int,int>> band;
                    band.push_back({fi,axis});
                    visited[fi][axis]=true;
                    bool manifoldBand=true;
                    for(size_t bi=0;bi<band.size();bi++){
                        auto [q,ax]=band[bi];
                        const auto& f=faces[q];
                        for(int side=0;side<2;side++){
                            int k=ax+side*2; // edges to be bisected!
                            if(f[k]==f[(k+1)&3]){manifoldBand=false;continue;}
                            int nb=nbFace[q][k];
                            if(nb==-2){manifoldBand=false;continue;}
                            if(nb>=0){
                                int nbAx=nbSlot[q][k]&1;
                                if(!visited[nb][nbAx]){
                                    visited[nb][nbAx]=true;
                                    band.push_back({nb,nbAx});
                                }
                            }
                        }
                    }
                    if(!manifoldBand||band.empty())continue;
                    // Deduplicate per-face entries so a band turning around a pole and self-crossing
                    // a face on both axes does not mix cross-axis lengths into sumLong/sumCross.
                    // Orthogonal bands crossing an already-scheduled face are allowed and promote splitAxis[q] to 2.
                    ++curStamp;
                    Loop uniqueFaces;
                    uniqueFaces.reserve(band.size());
                    for(auto [q,ax]:band){
                        if(faceStamp[q]!=curStamp){
                            faceStamp[q]=curStamp;
                            faceMask[q]=1<<ax;
                            uniqueFaces.push_back(q);
                        }else{
                            faceMask[q]|=(1<<ax);
                        }
                    }
                    if(uniqueFaces.empty())continue;
                    double maxLong=0.0,sumLong=0.0,sumCross=0.0;
                    edgeLens.clear();
                    edgeLens.reserve(uniqueFaces.size());
                    bool bandFinite=true;
                    for(int q:uniqueFaces){
                        const auto& f=faces[q];
                        double e0=std::sqrt(mag2(p[f[1]]-p[f[0]]));
                        double e1=std::sqrt(mag2(p[f[2]]-p[f[1]]));
                        double e2=std::sqrt(mag2(p[f[3]]-p[f[2]]));
                        double e3=std::sqrt(mag2(p[f[0]]-p[f[3]]));
                        if(!std::isfinite(e0)||!std::isfinite(e1)||!std::isfinite(e2)||!std::isfinite(e3)){
                            bandFinite=false;
                            break;
                        }
                        double avg02=0.5*(e0+e2),avg13=0.5*(e1+e3);
                        double avgL=0.0,avgW=0.0,fMaxL=0.0;
                        if(faceMask[q]==1){
                            avgL=avg02;avgW=avg13;fMaxL=(std::max)(e0,e2);
                        }else if(faceMask[q]==2){
                            avgL=avg13;avgW=avg02;fMaxL=(std::max)(e1,e3);
                        }else{
                            // Self-crossed around a pole: use primary (longer) axis without cross-axis dilution
                            if(avg02>=avg13){avgL=avg02;avgW=avg13;fMaxL=(std::max)(e0,e2);}
                            else{avgL=avg13;avgW=avg02;fMaxL=(std::max)(e1,e3);}
                        }
                        maxLong=(std::max)(maxLong,fMaxL);
                        sumLong+=avgL;
                        sumCross+=avgW;
                        edgeLens.push_back(avgL);
                    }
                    if(!bandFinite||edgeLens.empty())continue;
                    const size_t M=edgeLens.size();
                    double meanL=sumLong/double(M);
                    double meanW=(std::max)(1e-6,sumCross/double(M));
                    // Robust lower-tail guard (ignores single pinched outlier quad on M>=2 bands)
                    double p10L=meanL;
                    if(M==1){
                        p10L=edgeLens[0];
                    }else{
                        size_t pIdx=(std::min)(M-1,(std::max)(size_t(1),M/10));
                        std::nth_element(edgeLens.begin(),edgeLens.begin()+std::ptrdiff_t(pIdx),edgeLens.end());
                        p10L=edgeLens[pIdx];
                    }
                    bool needSplit=(meanL>maxEdgeMm||maxLong>maxEdgeMm*1.35||(meanL/meanW)>maxAspect);
                    if(needSplit&&meanL*0.5>=minE&&p10L*0.5>=minE*0.35){
                        for(auto [q,ax]:band){
                            if(splitAxis[q]<0)splitAxis[q]=ax;
                            else if(splitAxis[q]!=ax)splitAxis[q]=2;
                        }
                        bandsSplitThisPass++;
                    }
                }
            }
            if(bandsSplitThisPass==0)break;
            vector<int> edgeMid(edgeKeys.size(),-1);
            auto getMid=[&](int fi,int slot,int a,int b){
                const int eid=edgeId[fi][slot];
                if(edgeMid[size_t(eid)]>=0)return edgeMid[size_t(eid)];
                int mIdx=add((p[a]+p[b])*0.5,(uv[a]+uv[b])*0.5);
                edgeMid[size_t(eid)]=mIdx;
                return mIdx;
            };
            vector<Quad> newFaces;newFaces.reserve(faces.size()*2);
            Loop newGroup;newGroup.reserve(faces.size()*2);
            for(int fi=0;fi<nf;fi++){
                auto f=faces[fi];
                int tag=group[fi];
                if(splitAxis[fi]==0){
                    int m0=getMid(fi,0,f[0],f[1]);
                    int m2=getMid(fi,2,f[2],f[3]);
                    newFaces.push_back({f[0],m0,m2,f[3]});newGroup.push_back(tag);
                    newFaces.push_back({m0,f[1],f[2],m2});newGroup.push_back(tag);
                    totalSplits++;
                }else if(splitAxis[fi]==1){
                    int m1=getMid(fi,1,f[1],f[2]);
                    int m3=getMid(fi,3,f[3],f[0]);
                    newFaces.push_back({f[0],f[1],m1,m3});newGroup.push_back(tag);
                    newFaces.push_back({m3,m1,f[2],f[3]});newGroup.push_back(tag);
                    totalSplits++;
                }else if(splitAxis[fi]==2){
                    int m0=getMid(fi,0,f[0],f[1]);
                    int m1=getMid(fi,1,f[1],f[2]);
                    int m2=getMid(fi,2,f[2],f[3]);
                    int m3=getMid(fi,3,f[3],f[0]);
                    int c=add((p[f[0]]+p[f[1]]+p[f[2]]+p[f[3]])*0.25,
                              (uv[f[0]]+uv[f[1]]+uv[f[2]]+uv[f[3]])*0.25);
                    newFaces.push_back({f[0],m0,c,m3});newGroup.push_back(tag);
                    newFaces.push_back({m0,f[1],m1,c});newGroup.push_back(tag);
                    newFaces.push_back({c,m1,f[2],m2});newGroup.push_back(tag);
                    newFaces.push_back({m3,c,m2,f[3]});newGroup.push_back(tag);
                    totalSplits++;
                }else{
                    newFaces.push_back(f);newGroup.push_back(tag);
                }
            }
            if(!creases.empty()){
                for(size_t eid=0;eid<edgeMid.size();++eid){
                    const int mIdx=edgeMid[eid];
                    if(mIdx<0)continue;
                    const uint64_t key=edgeKeys[eid];
                    Edge e{int(key>>32),int(key&0xFFFFFFFFu)};
                    auto it=creases.find(e);
                    if(it!=creases.end()&&it->second>1e-6){
                        double s=it->second;
                        creases.erase(it);
                        creases[edge(e.first,mIdx)]=s;
                        creases[edge(mIdx,e.second)]=s;
                    }
                }
            }
            faces.swap(newFaces);
            group.swap(newGroup);
        }
        return totalSplits;
    }
    void append(const Mesh& b){
        if(this==&b){Mesh copy(b);append(copy);return;}
        int first=num();
        p.insert(p.end(),b.p.begin(),b.p.end());
        if(uv.size()!=size_t(first))uv.resize(size_t(first),V{});
        if(b.uv.size()>=size_t(b.num()))
            uv.insert(uv.end(),b.uv.begin(),b.uv.begin()+std::ptrdiff_t(b.num()));
        else{
            uv.insert(uv.end(),b.uv.begin(),b.uv.end());
            uv.resize(p.size(),V{});
        }
        if(group.size()!=faces.size())group.resize(faces.size(),0);
        for(auto f:b.faces){for(int& i:f)i+=first;faces.push_back(f);}
        if(b.group.size()>=b.faces.size())
            group.insert(group.end(),b.group.begin(),b.group.begin()+std::ptrdiff_t(b.faces.size()));
        else{
            group.insert(group.end(),b.group.begin(),b.group.end());
            group.resize(faces.size(),0);
        }
        for(const auto& [e,s]:b.creases){
            if(s>1e-6)creases[edge(e.first+first,e.second+first)]=s;
        }
    }
    // Excise a rectangular patch before extrusion. Never cut already subdivided triangles.
    Loop hole(const Grid& g,int lo,int hi,int start,int width){
        if(g.empty()||lo<0||hi<=lo||hi>=int(g.size())||width<=0){
            throw std::runtime_error(name+" invalid hole bounds");
        }
        for(int r=lo;r<=hi;r++){
            if(g[r].empty()||width>=int(g[r].size())){
                throw std::runtime_error(name+" invalid hole width");
            }
        }
        Loop loop;
        loop.reserve(size_t(2*(width+(hi-lo))));
        for(int i=0;i<width;i++)loop.push_back(at(g[lo],start+i));
        for(int r=lo;r<hi;r++)loop.push_back(at(g[r],start+width));
        for(int i=width;i>0;i--)loop.push_back(at(g[hi],start+i));
        for(int r=hi;r>lo;r--)loop.push_back(at(g[r],start));
        vector<bool> patch(size_t(num()),false);
        for(int r=lo;r<=hi;r++){
            for(int i=0;i<=width;i++){
                int idx=at(g[r],start+i);
                if(idx<0||idx>=num())throw std::runtime_error(name+" hole vertex out of range");
                patch[idx]=true;
            }
        }
        if(group.size()!=faces.size())group.resize(faces.size(),0);
        auto n=faces.size();
        size_t expected=size_t(hi-lo)*size_t(width);
        size_t removed=0;
        for(size_t i=0;i<n;i++){
            const auto& f=faces[i];
            if(patch[f[0]]&&patch[f[1]]&&patch[f[2]]&&patch[f[3]])removed++;
        }
        if(removed!=expected)throw std::runtime_error(name+" invalid hole");
        size_t kept=0;
        for(size_t i=0;i<n;i++){
            auto f=faces[i];
            if(patch[f[0]]&&patch[f[1]]&&patch[f[2]]&&patch[f[3]])continue;
            faces[kept]=f;group[kept++]=group[i];
        }
        faces.resize(kept);group.resize(kept);
        if(!creases.empty()){
            vector<uint64_t> liveEdges;
            liveEdges.reserve(faces.size()*4);
            for(const auto& f:faces){
                for(int k=0;k<4;k++)liveEdges.push_back(packEdge(f[k],f[(k+1)&3]));
            }
            std::sort(liveEdges.begin(),liveEdges.end());
            liveEdges.erase(std::unique(liveEdges.begin(),liveEdges.end()),liveEdges.end());
            for(auto it=creases.begin();it!=creases.end();){
                uint64_t key=packEdge(it->first.first,it->first.second);
                if(!std::binary_search(liveEdges.begin(),liveEdges.end(),key))it=creases.erase(it);
                else ++it;
            }
        }
        return loop;
    }
    void compact(){
        if(group.size()!=faces.size())group.resize(faces.size(),0);
        if(uv.size()!=p.size())uv.resize(p.size(),V{});
        const int nv=num();
        Loop perm(nv,-1);
        for(size_t fi=0;fi<faces.size();++fi){
            const auto& f=faces[fi];
            for(int k=0;k<4;++k){
                if(f[k]<0||f[k]>=nv){
                    throw std::out_of_range(name+" face vertex index out of range in compact()");
                }
                if(f[k]==f[(k+1)&3]){
                    throw std::runtime_error(name+" degenerate collapsed edge in face "+std::to_string(fi));
                }
                perm[f[k]]=0;
            }
            if(f[0]==f[2]||f[1]==f[3]){
                throw std::runtime_error(name+" degenerate diagonal vertex in face "+std::to_string(fi));
            }
        }
        int k=0;
        for(int i=0;i<nv;i++)if(perm[i]==0){perm[i]=k;p[k]=p[i];uv[k++]=uv[i];}
        p.resize(k);uv.resize(k);
        for(auto& f:faces)for(int& i:f)i=perm[i];
        if(!creases.empty()){
            std::map<Edge,double> remapped;
            for(const auto& [e,s]:creases){
                if(e.first>=0&&e.first<int(perm.size())&&e.second>=0&&e.second<int(perm.size())){
                    int na=perm[e.first],nb=perm[e.second];
                    if(na>=0&&nb>=0&&na!=nb&&s>1e-6)remapped[edge(na,nb)]=s;
                }
            }
            creases.swap(remapped);
        }
    }
    // Pair edge directions on each connected component, then orient closed shells by enclosed volume
    // and open shells (boundaryEdges > 0) consistently without volume-inversion.
    int orient(bool requireClosed){
        compact();
        int nf=int(faces.size());
        if(nf==0)return 0;
        struct OrientEdge{uint64_t key;int face;int dir;};
        vector<OrientEdge> edges;
        edges.reserve(size_t(nf)*4);
        for(int i=0;i<nf;i++){
            const auto& f=faces[i];
            for(int j=0;j<4;j++){
                int a=f[j],b=f[(j+1)&3];
                edges.push_back({packEdge(a,b),i,a<b?1:-1});
            }
        }
        std::sort(edges.begin(),edges.end(),[](const OrientEdge& x,const OrientEdge& y){return x.key<y.key;});
        vector<std::array<Edge,4>> graph(nf);
        vector<int> graphDeg(nf,0);
        vector<int> bndCount(nf,0);
        for(size_t lo=0;lo<edges.size();){
            size_t hi=lo+1;
            while(hi<edges.size()&&edges[hi].key==edges[lo].key)++hi;
            size_t cnt=hi-lo;
            if(cnt>2||(requireClosed&&cnt!=2)){
                int v0=int(edges[lo].key>>32);
                throw std::runtime_error(name+" nonmanifold edge "+std::to_string(v0));
            }
            if(cnt==1){
                bndCount[edges[lo].face]++;
            }else{
                int i=edges[lo].face,a=edges[lo].dir;
                int j=edges[lo+1].face,b=edges[lo+1].dir;
                int rel=-a*b;
                graph[i][graphDeg[i]++]={j,rel};
                graph[j][graphDeg[j]++]={i,rel};
            }
            lo=hi;
        }
        Loop sign(nf,0);
        int count=0;
        auto isFinV=[](const V& v){return std::isfinite(v.x)&&std::isfinite(v.y)&&std::isfinite(v.z);};
        for(int i=0;i<nf;i++)if(!sign[i]){
            count++;
            Loop shell{i};sign[i]=1;
            double vol=0;
            bool hasRef=false;
            V refPt{};
            int boundaryEdges=0;
            int signSum=0;
            for(size_t k=0;k<shell.size();k++){
                int h=shell[k];
                boundaryEdges+=bndCount[h];
                signSum+=sign[h];
                for(int di=0;di<graphDeg[h];++di){
                    auto [j,m]=graph[h][di];
                    if(sign[j]&&sign[j]!=sign[h]*m)throw std::runtime_error(name+" nonorientable");
                    if(!sign[j]){sign[j]=sign[h]*m;shell.push_back(j);}
                }
                auto [a,b,c,d]=faces[h];
                if(isFinV(p[a])&&isFinV(p[b])&&isFinV(p[c])&&isFinV(p[d])){
                    if(!hasRef){refPt=p[a];hasRef=true;}
                    double dv=sign[h]*dot(p[a]-refPt,cross(p[b]-p[d],p[c]-p[a]));
                    if(std::isfinite(dv))vol+=dv;
                }
            }
            if(!std::isfinite(vol))vol=0.0;
            int targetOrient=(boundaryEdges==0)?(vol<0?-1:1):(signSum>=0?1:-1);
            for(int h:shell)if(sign[h]*targetOrient<0)std::swap(faces[h][1],faces[h][3]);
        }
        return count;
    }
    // Keep Catmull-Clark positions, but avoid a second axial sample along
    // nearly linear runs. Remove complete rings only; no T-junctions.
    void thinBands(const vector<Quad>& original,int budget){
        if(original.empty()||faces.size()!=4*original.size())return;
        if(budget<=0||faces.size()*2<=size_t(budget))return;
        if(group.size()!=faces.size())group.resize(faces.size(),0);
        int n=int(original.size());
        struct ThinEdgeRef{uint64_t key;int face;int slot;};
        vector<ThinEdgeRef> he;
        he.reserve(size_t(n)*4);
        for(int i=0;i<n;i++){
            const auto& f=original[i];
            for(int k=0;k<4;k++)he.push_back({packEdge(f[k],f[(k+1)&3]),i,k});
        }
        std::sort(he.begin(),he.end(),[](const ThinEdgeRef& a,const ThinEdgeRef& b){return a.key<b.key;});
        vector<std::array<int,4>> nbFace(n,{-1,-1,-1,-1});
        vector<std::array<int,4>> nbSlot(n,{-1,-1,-1,-1});
        for(size_t lo=0;lo<he.size();){
            size_t hi=lo+1;
            while(hi<he.size()&&he[hi].key==he[lo].key)++hi;
            if(hi-lo==2&&he[lo].face!=he[lo+1].face){
                int f0=he[lo].face,s0=he[lo].slot;
                int f1=he[lo+1].face,s1=he[lo+1].slot;
                nbFace[f0][s0]=f1;nbSlot[f0][s0]=s1;
                nbFace[f1][s1]=f0;nbSlot[f1][s1]=s0;
            }else if(hi-lo!=1){
                for(size_t t=lo;t<hi;++t)nbFace[he[t].face][he[t].slot]=-2;
            }
            lo=hi;
        }
        // Scan closed rings along both {1,3} and {0,2} axes cleanly without T-junctions.
        vector<std::array<bool,2>> seen(n,{false,false});
        vector<int> faceStamp(n,0);
        int curStamp=0;
        std::multimap<double,vector<std::pair<int,int>>> candidates;
        for(int i=0;i<n;i++){
            for(int axis=0;axis<2;axis++){
                if(seen[i][axis])continue;
                vector<std::pair<int,int>> grp;
                grp.push_back({i,axis});
                seen[i][axis]=true;
                ++curStamp;
                faceStamp[i]=curStamp;
                bool complete=true;
                double error=0.0;
                for(size_t j=0;j<grp.size();j++){
                    auto [q,ax]=grp[j];
                    for(int side=0;side<2;side++){
                        int k=ax+side*2;
                        int h=nbFace[q][k];
                        if(h<0){complete=false;}
                        else{
                            int nbAx=nbSlot[q][k]&1;
                            if(!seen[h][nbAx]){
                                if(faceStamp[h]==curStamp){
                                    // Band self-crosses face h on both axes: cannot omit both axes cleanly
                                    complete=false;
                                }else{
                                    faceStamp[h]=curStamp;
                                }
                                seen[h][nbAx]=true;
                                grp.push_back({h,nbAx});
                            }
                        }
                        const auto& f=faces[4*q+k];
                        V v=p[faces[4*q+((k+1)&3)][0]]-p[f[0]],w=p[f[1]]-p[f[0]];
                        error=(std::max)(error,mag2(w-v*sat(dot(v,w)/(std::max)(mag2(v),1.e-16))));
                    }
                }
                if(complete&&grp.size()>=6)candidates.emplace(error,std::move(grp));
            }
        }
        vector<int> omitAxis(n,-1);
        int64_t tris=int64_t(8)*int64_t(n);
        double largest=0;
        for(const auto& [e,band]:candidates){
            if(tris<=int64_t(budget))break;
            bool clash=false;
            for(auto [q,ax]:band){
                if(omitAxis[q]>=0){clash=true;break;}
            }
            if(clash)continue;
            for(auto [q,ax]:band)omitAxis[q]=ax;
            tris-=int64_t(band.size())*int64_t(4);
            largest=e;
        }
        auto mergeCrease=[&](int a,int mid,int b){
            if(creases.empty())return;
            double s=0.0;
            auto it1=creases.find(edge(a,mid));
            if(it1!=creases.end()){s=(std::max)(s,it1->second);creases.erase(it1);}
            auto it2=creases.find(edge(mid,b));
            if(it2!=creases.end()){s=(std::max)(s,it2->second);creases.erase(it2);}
            if(s>1e-6){
                Edge ab=edge(a,b);
                auto itab=creases.find(ab);
                if(itab==creases.end()||s>itab->second)creases[ab]=s;
            }
        };
        vector<Quad> all;
        all.swap(faces);
        Loop tags;tags.swap(group);
        faces.reserve(all.size());
        group.reserve(all.size());
        for(int i=0;i<n;i++){
            auto f=all.begin()+4*i;
            if(omitAxis[i]<0){
                faces.insert(faces.end(),f,f+4);
                group.insert(group.end(),4,tags[4*i]);
            }else if(omitAxis[i]==1){
                // Dropping e1 (on v1-v2) and e3 (on v3-v0)
                mergeCrease(f[1][0],f[1][1],f[2][0]);
                mergeCrease(f[3][0],f[3][1],f[0][0]);
                quad(f[0][0],f[0][1],f[2][1],f[3][0]);
                quad(f[0][1],f[1][0],f[2][0],f[2][1]);
                mark(cursor()-2,tags[4*i]);
            }else{
                // Dropping e0 (on v0-v1) and e2 (on v2-v3)
                mergeCrease(f[0][0],f[0][1],f[1][0]);
                mergeCrease(f[2][0],f[2][1],f[3][0]);
                quad(f[0][0],f[1][0],f[1][1],f[3][1]);
                quad(f[3][1],f[1][1],f[2][0],f[3][0]);
                mark(cursor()-2,tags[4*i]);
            }
        }
        std::cout<<name<<": "<<n<<" control quads; max axial chord deviation "<<std::sqrt(largest)<<" mm\n";
        compact();
    }
    void subdivide(int levels=1,int budget=0){
        if(levels<=0||faces.empty())return;
        compact();
        for(const V& v:p){
            if(!std::isfinite(v.x)||!std::isfinite(v.y)||!std::isfinite(v.z)){
                throw std::invalid_argument(name+" non-finite vertex position in subdivide()");
            }
        }
        struct SubEdgeRef{uint64_t key;int face;int slot;};
        constexpr size_t kMaxInt=size_t((std::numeric_limits<int>::max)());
        for(int lv=0;lv<levels;lv++){
            if(group.size()!=faces.size())group.resize(faces.size(),0);
            if(uv.size()!=p.size())uv.resize(p.size(),V{});
            const size_t nvSz=p.size();
            const size_t nfSz=faces.size();
            if(nfSz>kMaxInt/5||nvSz>kMaxInt||nfSz*5+16>kMaxInt||nvSz>kMaxInt-(nfSz*5+16)){
                throw std::overflow_error(name+" subdivide() face/vertex count exceeds INT_MAX");
            }
            const int nv=int(nvSz);
            const int nf=int(nfSz);
            Mesh out{name};
            out.p.reserve(size_t(nv)+size_t(nf)*3+16);
            out.uv.reserve(size_t(nv)+size_t(nf)*3+16);
            out.p=p;
            out.uv=uv;
            for(V& t:out.uv)if(!std::isfinite(t.x)||!std::isfinite(t.y)||!std::isfinite(t.z))t=V{};
            vector<V> sums(nv),boundary(nv),neighborSum(nv);
            Loop val(nv,0),bval(nv,0);
            const bool hasCreases=!creases.empty();
            vector<V> creaseNbSum(hasCreases?size_t(nv):0);
            Loop creaseVal(hasCreases?size_t(nv):0,0);
            vector<double> creaseSharpSum(hasCreases?size_t(nv):0,0.0);
            Loop bCreaseVal(hasCreases?size_t(nv):0,0);
            vector<double> bCreaseSharpSum(hasCreases?size_t(nv):0,0.0);

            // 1. Face points & flat half-edge list
            const int baseFacePt=out.num();
            vector<SubEdgeRef> he;
            he.reserve(size_t(nf)*4);
            for(int fi=0;fi<nf;++fi){
                const auto& f=faces[fi];
                V mid{},tex{};
                for(int j=0;j<4;++j){
                    int vi=f[j];
                    mid+=p[vi]*0.25;
                    tex+=out.uv[vi]*0.25;
                }
                out.add(mid,tex);
                for(int j=0;j<4;++j){
                    int a=f[j],b=f[(j+1)&3];
                    he.push_back({packEdge(a,b),fi,j});
                    sums[a]+=mid;
                    val[a]++;
                }
            }
            std::sort(he.begin(),he.end(),[](const SubEdgeRef& x,const SubEdgeRef& y){return x.key<y.key;});

            // 2. Unique edge points in sorted (a, b) order (lockstep O(E+C) crease scan, zero std::map)
            vector<Quad> faceEdgePts(nf);
            auto creaseIt=creases.begin();
            for(size_t lo=0;lo<he.size();){
                size_t hi=lo+1;
                while(hi<he.size()&&he[hi].key==he[lo].key)++hi;
                const int count=int(hi-lo);
                if(count>2)throw std::runtime_error(name+" invalid subdivision edge");
                const int a=int(he[lo].key>>32);
                const int b=int(he[lo].key&0xFFFFFFFFu);
                double s=0.0;
                if(hasCreases){
                    Edge ij{a,b};
                    while(creaseIt!=creases.end()&&creaseIt->first<ij)++creaseIt;
                    if(creaseIt!=creases.end()&&creaseIt->first==ij&&creaseIt->second>1e-6){
                        s=creaseIt->second;
                    }
                }
                V sharpMid=(p[a]+p[b])*0.5;
                V uvMid=(out.uv[a]+out.uv[b])*0.5;
                int eIdx=-1;
                if(count==1){
                    eIdx=out.add(sharpMid,uvMid);
                    boundary[a]+=p[b];boundary[b]+=p[a];bval[a]++;bval[b]++;
                    if(s>0.0){
                        // Boundary crease propagation & corner pinning when 2 adjacent boundary edges are sharp
                        bCreaseVal[a]++;bCreaseVal[b]++;
                        bCreaseSharpSum[a]+=s;bCreaseSharpSum[b]+=s;
                        double childS=s-1.0;
                        if(childS>1e-6){
                            out.creases[edge(a,eIdx)]=childS;
                            out.creases[edge(b,eIdx)]=childS;
                        }
                    }
                }else{
                    V fMid0=out.p[baseFacePt+he[lo].face];
                    V fMid1=out.p[baseFacePt+he[lo+1].face];
                    V smoothPt=(p[a]+p[b]+fMid0+fMid1)*0.25;
                    V ePos=(s>0.0)?mix(smoothPt,sharpMid,sat(s)):smoothPt;
                    eIdx=out.add(ePos,uvMid);
                    if(s>0.0){
                        // DeRose-Kass-Truong (1998) interior crease accumulation & child sharpness propagation
                        creaseNbSum[a]+=p[b];creaseNbSum[b]+=p[a];
                        creaseVal[a]++;creaseVal[b]++;
                        creaseSharpSum[a]+=s;creaseSharpSum[b]+=s;
                        double childS=s-1.0;
                        if(childS>1e-6){
                            out.creases[edge(a,eIdx)]=childS;
                            out.creases[edge(b,eIdx)]=childS;
                        }
                    }
                }
                for(size_t t=lo;t<hi;++t){
                    faceEdgePts[he[t].face][he[t].slot]=eIdx;
                }
                neighborSum[a]+=p[b];neighborSum[b]+=p[a];
                sums[a]+=p[a]+p[b];sums[b]+=p[b]+p[a];
                lo=hi;
            }

            // 3. Emit 4*nf child quads in exact original face order
            out.faces.reserve(size_t(nf)*4);
            out.group.reserve(size_t(nf)*4);
            for(int fi=0;fi<nf;++fi){
                const auto& f=faces[fi];
                const auto& e=faceEdgePts[fi];
                const int c=baseFacePt+fi;
                const int tag=group[fi];
                for(int j=0;j<4;++j){
                    out.faces.push_back({f[j],e[j],c,e[(j+3)&3]});
                    out.group.push_back(tag);
                }
            }

            // 4. Original vertex update rules (Catmull-Clark + DKT98 interior & boundary creases)
            for(int i=0;i<nv;i++){
                if(bval[i]==2){
                    V smoothB=p[i]*0.75+boundary[i]*0.125;
                    if(hasCreases&&(creaseVal[i]>=1||bCreaseVal[i]>=2)){
                        // DKT98 boundary corner rule: interior crease meets boundary, or 2 adjacent sharp boundary edges
                        double sharpSum=0.0;
                        int sharpCnt=0;
                        if(creaseVal[i]>=1){sharpSum+=creaseSharpSum[i];sharpCnt+=creaseVal[i];}
                        if(bCreaseVal[i]>=2){sharpSum+=bCreaseSharpSum[i];sharpCnt+=bCreaseVal[i];}
                        double avgS=sharpSum/double(sharpCnt);
                        out.p[i]=mix(smoothB,p[i],sat(avgS));
                    }else{
                        out.p[i]=smoothB;
                    }
                }else if(bval[i]==0){
                    V smoothV=p[i];
                    if(val[i]<2)smoothV=p[i];
                    else if(val[i]==2)smoothV=p[i]*0.75+neighborSum[i]*0.125;
                    else{
                        double n=double(val[i]);
                        smoothV=p[i]*(1.0-3.0/n)+sums[i]/(n*n);
                    }
                    if(hasCreases&&creaseVal[i]>=2){
                        // DeRose-Kass-Truong (1998) vertex rules: k=2 crease, k>=3 corner (k=1 dart stays smooth)
                        double avgS=creaseSharpSum[i]/double(creaseVal[i]);
                        double blendV=sat(avgS);
                        V sharpV=(creaseVal[i]==2)?(p[i]*0.75+creaseNbSum[i]*0.125):p[i];
                        out.p[i]=mix(smoothV,sharpV,blendV);
                    }else{
                        out.p[i]=smoothV;
                    }
                }else throw std::runtime_error(name+" forked boundary");
            }
            if(budget&&lv==levels-1)out.thinBands(faces,budget);
            *this=std::move(out);
        }
    }
    vector<Tri> triangles() const {
        vector<Tri> tris;
        tris.reserve(faces.size()*2);
        const int nv=num();
        for(auto [a,b,c,d]:faces){
            if(a<0||a>=nv||b<0||b>=nv||c<0||c>=nv||d<0||d>=nv){
                throw std::out_of_range(name+" face vertex index out of range in triangles()");
            }
            bool useBD=mag2(p[b]-p[d])<mag2(p[c]-p[a]);
            // Guard against reflex/concave quad fold-over and 3-collinear-vertex zero-area triangles.
            const V nBD0=cross(p[b]-p[a],p[d]-p[a]);
            const V nBD1=cross(p[c]-p[b],p[d]-p[b]);
            const V nAC0=cross(p[b]-p[a],p[c]-p[a]);
            const V nAC1=cross(p[c]-p[a],p[d]-p[a]);
            const double dotBD=dot(nBD0,nBD1);
            const double dotAC=dot(nAC0,nAC1);
            const double minBD=(std::min)(mag2(nBD0),mag2(nBD1));
            const double minAC=(std::min)(mag2(nAC0),mag2(nAC1));
            const double rawScale2=(std::max)({mag2(p[b]-p[a]),mag2(p[c]-p[b]),mag2(p[d]-p[c]),mag2(p[a]-p[d])});
            const double eScale2=(std::isfinite(rawScale2)&&rawScale2>1e-30)?rawScale2:1e-30;
            const double degThresh=(eScale2<1e75)?(eScale2*eScale2*1e-18):1e-18;
            if(useBD&&((dotBD<0.0&&dotAC>=0.0)||(minBD<degThresh&&minAC>=degThresh&&dotAC>=0.0)))useBD=false;
            else if(!useBD&&((dotAC<0.0&&dotBD>=0.0)||(minAC<degThresh&&minBD>=degThresh&&dotBD>=0.0)))useBD=true;
            if(useBD){tris.push_back({a,b,d});tris.push_back({b,c,d});}
            else {tris.push_back({a,b,c});tris.push_back({a,c,d});}
        }
        return tris;
    }
};
inline void extend(Mesh& m,Grid& g,Loop row,bool closed=true){
    if(!g.empty())m.strip(g.back(),row,closed);
    g.push_back(std::move(row));
}
inline void ellipsoid(Mesh& m,V center,V radii,int count=12,int bands=8){
    if(bands<1||count<3)return;
    if(count%2!=0)count+=1;
    Grid g;
    for(int k=0;k<bands;k++){
        double a=pi*((k+.5)/bands-.5);
        extend(m,g,m.ring(count,[&](double t){return center+V{radii.x*cos(a)*sin(t),radii.y*sin(a),radii.z*cos(a)*cos(t)};}));
    }
    m.gridCap(g.front());
    m.gridCap(g.back());
}
// Pole-free all-quad Cube-Sphere ellipsoid (max vertex valence = 4, zero polar pinching!).
// Assigns continuous seam-free orthographic/folded placeholder UVs (0.5 + 0.5*s.x, 0.5 - 0.5*s.y)
// so welded -Z meridian vertices never suffer 0->1 wraparound stretching; unwrap via
// uv_harmonic::unwrapHarmonic() before baking non-overlapping Stage 4 textures.
inline void quadEllipsoid(Mesh& m,V center,V radii,int segs=4){
    int n=(std::max)(1,segs);
    std::map<std::array<int,3>,int> vmap;
    auto getV=[&](int ix,int iy,int iz){
        std::array<int,3> key{ix,iy,iz};
        auto it=vmap.find(key);
        if(it!=vmap.end())return it->second;
        double x=double(ix)/n,y=double(iy)/n,z=double(iz)/n;
        double x2=x*x,y2=y*y,z2=z*z;
        // Analytical cube-to-sphere mapping (near-uniform quad area!)
        V s{
            x*std::sqrt((std::max)(0.0,1.0-0.5*y2-0.5*z2+(y2*z2)/3.0)),
            y*std::sqrt((std::max)(0.0,1.0-0.5*z2-0.5*x2+(z2*x2)/3.0)),
            z*std::sqrt((std::max)(0.0,1.0-0.5*x2-0.5*y2+(x2*y2)/3.0))
        };
        V pt{center.x+radii.x*s.x,center.y+radii.y*s.y,center.z+radii.z*s.z};
        // Continuous folded placeholder UVs (avoids -Z meridian atan2 0->1 jump across welded edges).
        // Run uv_harmonic::unwrapHarmonic() for non-overlapping atlas UVs prior to Stage 4 baking.
        double u=sat(0.5+0.5*s.x);
        double v=sat(0.5-0.5*s.y);
        int idx=m.add(pt,{u,v,0.0});
        vmap[key]=idx;
        return idx;
    };
    auto emitFace=[&](auto coordFn){
        for(int j=0;j<n;j++){
            for(int i=0;i<n;i++){
                int a=coordFn(2*i-n,2*j-n);
                int b=coordFn(2*(i+1)-n,2*j-n);
                int c=coordFn(2*(i+1)-n,2*(j+1)-n);
                int d=coordFn(2*i-n,2*(j+1)-n);
                m.quad(a,b,c,d);
            }
        }
    };
    emitFace([&](int u,int v){return getV(u,v,n);});    // +Z
    emitFace([&](int u,int v){return getV(-u,v,-n);});  // -Z
    emitFace([&](int u,int v){return getV(n,v,-u);});   // +X
    emitFace([&](int u,int v){return getV(-n,v,u);});   // -X
    emitFace([&](int u,int v){return getV(u,n,-v);});   // +Y
    emitFace([&](int u,int v){return getV(u,-n,v);});   // -Y
}
// A swept oval is used for trim, eyebrows, loops of hardware and bound garment hems.
inline void cord(Mesh& m,const vector<V>& path,vector<double> radius,int n=6,bool closed=false){
    if(path.size()<(closed?3u:2u)||radius.empty()||n<3)return;
    for(const V& pt:path){
        if(!std::isfinite(pt.x)||!std::isfinite(pt.y)||!std::isfinite(pt.z))
            throw std::invalid_argument(m.name+" cord path vertex must be finite");
    }
    for(double r:radius){
        if(!std::isfinite(r)||r<=1e-6)throw std::invalid_argument(m.name+" cord radius must be finite and > 0");
    }
    // Open cords require even-sided caps for pure non-degenerate all-quad closure
    if(!closed&&(n%2!=0))n+=1;
    Grid g;int len=int(path.size());
    V initDir=unit(path[1]-path[0]);
    if(mag2(initDir)<=1e-24)initDir=V{0,1,0};
    V axis=abs(initDir.z)<.85?V{0,0,1}:V{0,1,0};
    for(int k=0;k<len;k++){
        V dir=unit(path[closed?(k+1)%len:(std::min)(len-1,k+1)]-path[closed?(k+len-1)%len:(std::max)(0,k-1)]);
        if(mag2(dir)<=1e-24)dir=initDir;
        if(mag2(cross(axis,dir))<1e-12)axis=abs(dir.z)<.85?V{0,0,1}:V{0,1,0};
        V other=unit(cross(axis,dir));axis=unit(cross(dir,other));
        double r=radius[k%radius.size()];
        extend(m,g,m.ring(n,[&](double a){return path[k]+(axis*cos(a)+other*sin(a))*r;}));
    }
    if(closed){
        // Compensate 3D closed-loop holonomy twist with orientation-preserving (sign=+1) cyclic shift.
        const Loop& last=g.back();
        const Loop& first=g.front();
        int bestShift=0;
        double bestCost=std::numeric_limits<double>::infinity();
        for(int sh=0;sh<n;++sh){
            double cost=0.0;
            for(int j=0;j<n;++j)cost+=mag2(m.p[last[j]]-m.p[first[(j+sh)%n]]);
            if(std::isfinite(cost)&&cost<bestCost){bestCost=cost;bestShift=sh;}
        }
        Loop aligned(n);
        for(int j=0;j<n;++j)aligned[j]=first[(j+bestShift)%n];
        m.strip(last,aligned);
    }else{
        m.cap(g.front());m.cap(g.back());
    }
}
struct Anatomy {
    std::map<string,V> joints,marks;
    V joint(string key) const {return joints.at(key);}
    V mark(string key) const {return marks.at(key);}
};
using Parts=vector<Mesh>;
void writeGLB(const string& file,const Parts& parts);
int inspect(const Parts& parts,const string& path);
}
#endif // AVATAR_SUBDIV_HPP
