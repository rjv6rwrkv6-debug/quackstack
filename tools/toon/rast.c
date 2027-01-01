// Small software renderer: toon shading, ink hulls, shadow map, endless-zoom ground and sky.
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <stdint.h>
#define MW 1080
#define MH 1920
#define SS 2
#define SM 2048
typedef struct{int nv,nt;float*p,*n,*o;float*c;int*t;}Mesh;
typedef struct{int mesh,flags;float m[12];float col[3],shade[3];float line,emis,spec,rim;float d[8];}Inst;
enum{CAST=1,NOINK=2,FLAT=4,NOFOG=8,DEFORM=16,NOSHADOW=32,HERO=64,GLOBE=128,SPOT=256,SHONLY=512,GLOSS=1024};
typedef struct{float cam[3],r[3],u[3],f[3];float focal,cx,cy;float L[3];
  double S;float space;float R;float cloudT;float fogc[3];float ext;float blob[4];float t;float dark;
  float lp[4],ax[3],spot[3];float sand,spin;}Frame; // lp: point light position, lp[3]=1 turns it on (L is then only a fill direction); ax: beam axis; spot: tan of inner and outer edge of the beam (SPOT things only), tan covered by the shadow map; sand 0..1: desert instead of grass; spin: turns the planet round the axis through the origin
static Mesh ms[256];
static float *zb;static uint16_t*ib;static int16_t*nb;static uint8_t*cb;static float*sm;
static int GW=MW,GH=MH;
static inline float cl(float x,float a,float b){return x<a?a:x>b?b:x;}
static inline float ss(float a,float b,float x){x=cl((x-a)/(b-a),0,1);return x*x*(3-2*x);}
static inline float mixf(float a,float b,float t){return a+(b-a)*t;}
static inline float dot3(const float*a,const float*b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
static inline void nrm(float*a){float l=1.f/sqrtf(dot3(a,a)+1e-20f);a[0]*=l;a[1]*=l;a[2]*=l;}
void init(int w,int h){GW=w;GH=h;if(!zb){zb=malloc(4L*MW*MH*SS*SS);ib=malloc(2L*MW*MH*SS*SS);nb=malloc(6L*MW*MH*SS*SS);cb=malloc(3L*MW*MH*SS*SS);sm=malloc(4L*SM*SM);}}
void set_mesh(int id,int nv,const float*v,int nt,const int*t){Mesh*m=&ms[id];free(m->p);free(m->n);free(m->o);free(m->c);free(m->t);
  m->nv=nv;m->nt=nt;m->p=malloc(12L*nv);m->n=malloc(12L*nv);m->o=malloc(12L*nv);m->c=malloc(12L*nv);m->t=malloc(12L*nt);
  for(int i=0;i<nv;i++)for(int k=0;k<3;k++){m->p[i*3+k]=v[i*12+k];m->n[i*3+k]=v[i*12+3+k];m->o[i*3+k]=v[i*12+6+k];m->c[i*3+k]=v[i*12+9+k];}
  memcpy(m->t,t,12L*nt);}
// --- noise ---
static inline uint32_t h2(int64_t x,int64_t y){uint64_t h=(uint64_t)x*0x9E3779B97F4A7C15ull^(uint64_t)y*0xC2B2AE3D27D4EB4Full;h^=h>>29;h*=0xBF58476D1CE4E5B9ull;h^=h>>32;return(uint32_t)h;}
static float vn(double x,double y){double fx=floor(x),fy=floor(y);int64_t i=(int64_t)fx,j=(int64_t)fy;float u=x-fx,v=y-fy;u=u*u*(3-2*u);v=v*v*(3-2*v);
  float a=h2(i,j)*2.3283064e-10f,b=h2(i+1,j)*2.3283064e-10f,c=h2(i,j+1)*2.3283064e-10f,d=h2(i+1,j+1)*2.3283064e-10f;return mixf(mixf(a,b,u),mixf(c,d,u),v);}
static float vn3(float x,float y,float z){float fz=floorf(z),w=z-fz;w=w*w*(3-2*w);return mixf(vn(x+fz*37.1,y+fz*17.7),vn(x+(fz+1)*37.1,y+(fz+1)*17.7),w);}
static float fb3(float x,float y,float z,int o){float s=0,a=.5f,t=0;for(int i=0;i<o;i++){s+=a*vn3(x,y,z);t+=a;a*=.52f;x=x*2.03f+11;y=y*2.03f+5;z=z*2.03f+7;}return s/t;}
// --- raster ---
typedef struct{float x,y,iz,n[3],c[3],s[3];}V;
static V*vb;static int vbn;
static inline float smo(float a,float b,float x){return ss(a,b,x);}
static void rotx(float*p,float a){float c=cosf(a),s=sinf(a),y=p[1],z=p[2];p[1]=y*c-z*s;p[2]=y*s+z*c;}
static void roty(float*p,float a){float c=cosf(a),s=sinf(a),x=p[0],z=p[2];p[0]=x*c+z*s;p[2]=-x*s+z*c;}
static void rotz(float*p,float a){float c=cosf(a),s=sinf(a),x=p[0],y=p[1];p[0]=x*c-y*s;p[1]=x*s+y*c;}
#define NY 0.545f
#define NZ 0.02f
static void deform(const float*d,float*p,float*n,float*o){ // head pitch,yaw,roll, bulge y, bulge amp, belly
  float y=p[1];
  if(d[4]>0){float b=d[4]*expf(-(y-d[3])*(y-d[3])/(.075f*.075f));float ax=p[0],az=p[2]-.05f,l=sqrtf(ax*ax+az*az)+1e-4f;p[0]+=ax/l*b;p[2]+=az/l*b*(az>0?1.25f:.6f);
     float g=-b*2*(y-d[3])/(.075f*.075f);n[1]-=g*.8f;nrm(n);}
  if(d[5]!=0){float b=d[5]*expf(-(y-.30f)*(y-.30f)/(.17f*.17f));float ax=p[0],az=p[2]-.0f,l=sqrtf(ax*ax+az*az)+1e-4f;p[0]+=ax/l*b;p[2]+=az/l*b;}
  float w=ss(.44f,.66f,y);
  if(w>0){float q[3]={p[0],p[1]-NY,p[2]-NZ};rotz(q,d[2]*w);rotx(q,d[0]*w);roty(q,d[1]*w);p[0]=q[0];p[1]=q[1]+NY;p[2]=q[2]+NZ;
    rotz(n,d[2]*w);rotx(n,d[0]*w);roty(n,d[1]*w);rotz(o,d[2]*w);rotx(o,d[0]*w);roty(o,d[1]*w);}
}
static void tri(const V*a,const V*b,const V*c,uint16_t id,int sign){
  int W=GW*SS,H=GH*SS;float ar=(b->x-a->x)*(c->y-a->y)-(b->y-a->y)*(c->x-a->x);
  if(ar*sign<=0)return; 
  float mnx=fminf(a->x,fminf(b->x,c->x)),mxx=fmaxf(a->x,fmaxf(b->x,c->x)),mny=fminf(a->y,fminf(b->y,c->y)),mxy=fmaxf(a->y,fmaxf(b->y,c->y));
  if(mxx<0||mxy<0||mnx>=W||mny>=H)return;
  int x0=mnx<0?0:(int)mnx,x1=mxx>=W?W-1:(int)mxx,y0=mny<0?0:(int)mny,y1=mxy>=H?H-1:(int)mxy;float inv=1.f/ar;
  float e0x=(b->y-c->y)*inv,e0y=(c->x-b->x)*inv,e1x=(c->y-a->y)*inv,e1y=(a->x-c->x)*inv;
  for(int y=y0;y<=y1;y++){float py=y+.5f,px=x0+.5f;
    float w0=(px-c->x)*e0x+(py-c->y)*e0y,w1=(px-c->x)*e1x+(py-c->y)*e1y;long k=(long)y*W+x0;
    for(int x=x0;x<=x1;x++,k++,w0+=e0x,w1+=e1x){float w2=1-w0-w1;if(w0<0||w1<0||w2<0)continue;
      float iz=w0*a->iz+w1*b->iz+w2*c->iz;if(iz<=zb[k])continue;zb[k]=iz;ib[k]=id;
      if(!(id&0x8000)){for(int q=0;q<3;q++){nb[k*3+q]=(int16_t)((w0*a->n[q]+w1*b->n[q]+w2*c->n[q])*32000);float cc=w0*a->c[q]+w1*b->c[q]+w2*c->c[q];cb[k*3+q]=cc<0?0:cc>255?255:(uint8_t)cc;}}
    }}}
static void tris(const float*a,const float*b,const float*c){ // shadow map, nearest to the light
  float ar=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);if(fabsf(ar)<1e-6f)return;
  float mnx=fminf(a[0],fminf(b[0],c[0])),mxx=fmaxf(a[0],fmaxf(b[0],c[0])),mny=fminf(a[1],fminf(b[1],c[1])),mxy=fmaxf(a[1],fmaxf(b[1],c[1]));
  if(mxx<0||mxy<0||mnx>=SM||mny>=SM)return;int x0=mnx<0?0:mnx,x1=mxx>=SM?SM-1:mxx,y0=mny<0?0:mny,y1=mxy>=SM?SM-1:mxy;float inv=1/ar;
  for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){float px=x+.5f,py=y+.5f;
    float w0=((b[1]-c[1])*(px-c[0])+(c[0]-b[0])*(py-c[1]))*inv,w1=((c[1]-a[1])*(px-c[0])+(a[0]-c[0])*(py-c[1]))*inv,w2=1-w0-w1;if(w0<0||w1<0||w2<0)continue;
    float z=w0*a[2]+w1*b[2]+w2*c[2];if(z<sm[y*SM+x])sm[y*SM+x]=z;}}
static float lr[3],lu[3],ld[3],lsc;static const float*PL;static float spx,spy;
static inline void lproj(const float*P,float bias,float*o){float q[3]={P[0]-PL[0],P[1]-PL[1],P[2]-PL[2]};float z=dot3(q,ld);if(z<.05f){o[0]=o[1]=-1e4f;o[2]=0;return;}o[0]=dot3(q,lr)/z*lsc+SM/2;o[1]=dot3(q,lu)/z*lsc+SM/2;o[2]=-1/fmaxf(z-bias,.01f);}
static inline float shad(const float*P,float bias){float q[3]={P[0],P[1],P[2]};float x,y,z;if(PL){float o[3];lproj(P,bias*3,o);x=o[0];y=o[1];z=o[2];}else{x=dot3(q,lr)*lsc+SM/2;y=dot3(q,lu)*lsc+SM/2;z=dot3(q,ld)-bias;}
  if(x<2||y<2||x>SM-3||y>SM-3)return 1;int ix=x-.5f,iy=y-.5f;float fx=x-.5f-ix,fy=y-.5f-iy;float s=0;
  float g[3]={1-fx,1,fx},h[3]={1-fy,1,fy};
  for(int j=0;j<3;j++)for(int i=0;i<3;i++)s+=g[i]*h[j]*(z<=sm[(iy+j)*SM+ix+i]);return s*.25f;}
static float shadsoft(const float*P){ // soft edge for a point light shadow on walls and floors: 5x5 taps, tent weights
  float o[3],s=0,w=0;lproj(P,.02f,o);
  for(int j=-2;j<=2;j++)for(int i=-2;i<=2;i++){float x=o[0]+i*1.1f,y=o[1]+j*1.1f,g=(3-abs(i))*(3-abs(j));w+=g;if(x<2||y<2||x>SM-3||y>SM-3){s+=g;continue;}int ix=x-.5f,iy=y-.5f;float fx=x-.5f-ix,fy=y-.5f-iy;const float*q=&sm[iy*SM+ix];
    s+=g*((1-fy)*((1-fx)*(o[2]<=q[0])+fx*(o[2]<=q[1]))+fy*((1-fx)*(o[2]<=q[SM])+fx*(o[2]<=q[SM+1])));}
  return s/w;}
// --- background ---
static float hR,hm,L10;static const Frame*F;static float dip,camR;
static void m3(float*c,const float*b,float t){for(int k=0;k<3;k++)c[k]+=(b[k]-c[k])*t;}
#define COL(n,r,g,b) static const float n[3]={r,g,b}
COL(MD,86,170,76);COL(MM,122,196,82);COL(ML,164,218,100);
COL(TD,104,170,92);COL(TM,140,192,110);COL(TL,176,210,130);
COL(CD,150,160,164);COL(CM,184,190,186);COL(CL,208,210,200);
COL(FD,58,124,84);COL(FM,98,160,92);COL(FL,176,190,104);
static void ground(const float*P,float dist,float cosv,float*c){
  double X=(double)P[0]*hm,Z=(double)P[2]*hm;float px=1.f/F->focal*SS; // units per pixel at distance 1
  float fp=dist*px/fmaxf(cosv,.08f)*hm;
  float s=0,tw=0;int k0=(int)floorf(L10)-1;
  for(int k=k0;k<k0+4;k++)for(int q=0;q<2;q++){double lam=pow(10,k)*(q?3.3:1.);float w=ss(-1.3f,-.3f,k+(q?.52f:0)-L10)*(1-ss(1.2f,2.4f,k+(q?.52f:0)-L10));w*=ss(.8f,3.f,lam/fp);if(w<=0)continue;
    s+=w*vn(X/lam+k*17.3+q*5.1,Z/lam*1.25+k*9.7);tw+=w;}
  float n=tw>0?s/tw:.5f;n=(n-.5f)*(1+.5f*fminf(tw,1.f))+.5f;
  float a=ss(.40f,.45f,n),b=ss(.57f,.62f,n);float m[3],t[3];
  float wT=ss(1.0f,1.7f,L10),wC=ss(2.0f,2.6f,L10)*(1-ss(3.1f,3.7f,L10)),wF=ss(3.0f,3.6f,L10);
  for(int q=0;q<3;q++){m[q]=mixf(mixf(MD[q],MM[q],a),ML[q],b);t[q]=mixf(mixf(TD[q],TM[q],a),TL[q],b);}m3(m,t,wT);
  for(int q=0;q<3;q++)t[q]=mixf(mixf(CD[q],CM[q],a),CL[q],b);m3(m,t,wC*.75f);
  for(int q=0;q<3;q++)t[q]=mixf(mixf(FD[q],FM[q],a),FL[q],b);m3(m,t,wF);
  // roads
  if(L10>.7f&&L10<3.6f){float w=ss(.8f,1.2f,L10)*(1-ss(1.9f,2.4f,L10));double g=64;double u=X/g+.31,v=Z/g+.27;float du=fabs(u-floor(u)-.5)*g,dv=fabs(v-floor(v)-.5)*g;float aa=fmaxf(fp,.15f);
    float r=fmaxf(1-ss(4.5f-aa,4.5f+aa,du),1-ss(4.5f-aa,4.5f+aa,dv))*w*ss(6,1.2f,fp/4.5f);float rc[3]={128,132,146};m3(m,rc,r*.9f);
    float ln=(du<dv?du:dv);if(fp<1.2f){float dash=du<dv?(Z/7-floor(Z/7)):(X/7-floor(X/7));float l=(1-ss(.18f,.18f+aa,ln))*(dash<.55f)*w;float wc[3]={246,240,214};m3(m,wc,l*.8f);}}
  // rivers and lakes at landscape scale
  if(L10>2.9f&&L10<6.6f){float w=ss(3.0f,3.5f,L10);double lam=9000;float r=vn(X/lam+3.3,Z/lam+8.1)*.65f+vn(X/lam*2.7+1.3,Z/lam*2.7)*.35f;float e=fabsf(r-.5f);float g=1-ss(.010f,.022f,e);float wc[3]={96,176,226};m3(m,wc,g*w*ss(9000,2500,fp));}
  if(F->sand>0){static const float A1[3]={236,188,120},A2[3]={246,210,146},A3[3]={253,229,176};for(int q=0;q<3;q++)t[q]=mixf(mixf(A1[q],A2[q],a),A3[q],b);m3(m,t,F->sand);}
  c[0]=m[0];c[1]=m[1];c[2]=m[2];}
static void planet(const float*N,float*c){ // N: unit normal on the globe
  float q[3]={N[0],N[1],N[2]};if(F->spin!=0)roty(q,-F->spin);float a=fb3(q[0]*1.7f+4.2f,q[1]*1.7f+1.9f,q[2]*1.7f+7.3f,5);float land=a+.10f*ss(.80f,1.f,N[1]);
  static const float O1[3]={34,104,190},O2[3]={62,150,220},G1[3]={92,170,92},G2[3]={150,196,104},D1[3]={226,200,134},I1[3]={246,250,255};
  float m[3];for(int k=0;k<3;k++)m[k]=O1[k];m3(m,O2,ss(.44f,.515f,land));float ld=ss(.522f,.530f,land);float v=fb3(q[0]*4+9,q[1]*4,q[2]*4+3,3);
  float g[3];for(int k=0;k<3;k++)g[k]=mixf(G1[k],G2[k],ss(.46f,.54f,v));m3(g,D1,ss(.56f,.62f,v+.05f*(1-fabsf(N[1]))));m3(m,g,ld);
  m3(m,I1,ss(.90f,.93f,fabsf(N[1])+.05f*(v-.5f))*(N[1]<0));
  float cw=fb3(q[0]*2.6f+F->t*.05f+20,q[1]*4.2f+3,q[2]*2.6f+9,5);float w=ss(.550f,.580f,cw);float wc[3]={255,255,255};m3(m,wc,w*.92f);
  memcpy(c,m,12);}
static void sky(const float*d,float*c){
  float e=asinf(cl(d[1],-1,1))+dip;float sp=F->space;
  static const float HZ[3]={214,242,252},MZ[3]={104,196,250},ZN[3]={36,120,226};float m[3];
  float a=ss(-.02f,.24f,e),b=ss(.12f,.75f,e);for(int k=0;k<3;k++)m[k]=mixf(mixf(HZ[k],MZ[k],a),ZN[k],b);
  float warm[3]={255,240,206};m3(m,warm,.55f*expf(-fabsf(e)*13));
  float sd=cl(dot3(d,F->L),0,1);
  if(sp>0){float n=fb3(d[0]*3+1,d[1]*3+4,d[2]*3+2,4);float S1[3]={10,12,34},S2[3]={44,26,84},S3[3]={18,58,104};float q[3]={S1[0],S1[1],S1[2]};m3(q,S2,ss(.45f,.75f,n)*.8f);m3(q,S3,ss(.5f,.8f,fb3(d[0]*4+9,d[1]*4,d[2]*4+8,3))*.55f);
    float az=atan2f(d[0],-d[2]),el=asinf(cl(d[1],-1,1));for(int l=0;l<2;l++){float g=l?70:34;double u=az*g,v=el*g;int64_t i=floor(u),j=floor(v);uint32_t h=h2(i+l*999,j+77);if((h&15)<5){float ox=((h>>8)&255)/255.f*.7f+.15f,oy=((h>>16)&255)/255.f*.7f+.15f;float dx=(u-i-ox)/g,dy=(v-j-oy)/g;float r=(.0011f+.0019f*((h>>24)&255)/255.f)*(l?.7f:1.2f);float s=1-ss(r*.5f,r,sqrtf(dx*dx+dy*dy));float tw=.75f+.25f*sinf(F->t*6+(h&63));for(int k=0;k<3;k++)q[k]+=s*(k==2?255:235)*tw;}}
    m3(m,q,sp);
    // atmosphere glow around the globe
    float o[3]={F->cam[0],F->cam[1]+hR,F->cam[2]};float tb=-dot3(o,d);if(tb>0){float bx=o[0]+d[0]*tb,by=o[1]+d[1]*tb,bz=o[2]+d[2]*tb;float bb=sqrtf(bx*bx+by*by+bz*bz)-hR;if(bb>-0.02f*hR){float nn[3]={bx,by,bz};nrm(nn);float lit=ss(-.5f,.4f,dot3(nn,F->L));float g=expf(-fmaxf(bb,0)/(.055f*hR));float A[3]={120,200,255};for(int k=0;k<3;k++)m[k]+=A[k]*g*sp*(.25f+.75f*lit)*.95f*F->cloudT;}}
  }
  float gl=powf(sd,10)*.30f*(1-sp)+powf(sd,60)*.35f;float wc[3]={255,248,222};m3(m,wc,cl(gl,0,1));m3(m,wc,ss(.9985f,.9990f,sd));
  memcpy(c,m,12);}
static inline float fogf(float z,float sp){return cl(.185f*log10f(fmaxf(z,8.f)/8.f),0,.80f)*(1-sp);}
void render(const Frame*fr,const Inst*in,int n,uint8_t*out,uint8_t*hero){
  F=fr;int W=GW*SS,H=GH*SS;long NS=(long)W*H;float foc=fr->focal*SS;float cx=fr->cx*SS,cy=fr->cy*SS;float lw=GW/1080.f*SS;
  hm=0.3*fr->S;hR=fr->R;L10=log10f(hm);
  camR=sqrtf(fr->cam[0]*fr->cam[0]+(fr->cam[1]+hR)*(fr->cam[1]+hR)+fr->cam[2]*fr->cam[2]);dip=camR>hR?acosf(cl(hR/camR,-1,1)):0;if(hR>1e5f)dip=sqrtf(2*fmaxf(fr->cam[1],0)/hR);
  memset(zb,0,4*NS);memset(ib,0,2*NS);
  // light basis
  PL=fr->lp[3]>0?fr->lp:0;for(int k=0;k<3;k++)ld[k]=PL?fr->ax[k]:-fr->L[k];float up[3]={0,1,0};lr[0]=ld[1]*up[2]-ld[2]*up[1];lr[1]=ld[2]*up[0]-ld[0]*up[2];lr[2]=ld[0]*up[1]-ld[1]*up[0];nrm(lr);
  lu[0]=lr[1]*ld[2]-lr[2]*ld[1];lu[1]=lr[2]*ld[0]-lr[0]*ld[2];lu[2]=lr[0]*ld[1]-lr[1]*ld[0];lsc=SM/(2*(PL?fr->spot[2]:fr->ext));for(long i=0;i<(long)SM*SM;i++)sm[i]=1e9f;
  for(int q=0;q<n;q++){const Inst*I=&in[q];const Mesh*M=&ms[I->mesh];const float*m=I->m;if(M->nv>vbn){vbn=M->nv+1000;vb=realloc(vb,sizeof(V)*vbn);}
    // cofactor matrix for normals
    float A[9]={m[5]*m[10]-m[6]*m[9],m[6]*m[8]-m[4]*m[10],m[4]*m[9]-m[5]*m[8],m[2]*m[9]-m[1]*m[10],m[0]*m[10]-m[2]*m[8],m[1]*m[8]-m[0]*m[9],m[1]*m[6]-m[2]*m[5],m[2]*m[4]-m[0]*m[6],m[0]*m[5]-m[1]*m[4]};
    float det=m[0]*A[0]+m[1]*A[1]+m[2]*A[2];int sg=det>=0?1:-1;if(sg<0)for(int k=0;k<9;k++)A[k]=-A[k];
    float ctr[3]={m[3],m[7],m[11]};
    static float *wo;static int won;if(M->nv>won){won=M->nv+1000;wo=realloc(wo,24L*won);}
    int anyn=0,alln=1;
    for(int i=0;i<M->nv;i++){float p[3]={M->p[i*3],M->p[i*3+1],M->p[i*3+2]},nn[3]={M->n[i*3],M->n[i*3+1],M->n[i*3+2]},oo[3]={M->o[i*3],M->o[i*3+1],M->o[i*3+2]};
      if(I->flags&DEFORM)deform(I->d,p,nn,oo);
      float P[3],N[3],O[3];for(int k=0;k<3;k++){P[k]=m[k*4]*p[0]+m[k*4+1]*p[1]+m[k*4+2]*p[2]+m[k*4+3];N[k]=A[k*3]*nn[0]+A[k*3+1]*nn[1]+A[k*3+2]*nn[2];O[k]=A[k*3]*oo[0]+A[k*3+1]*oo[1]+A[k*3+2]*oo[2];}nrm(N);nrm(O);
      memcpy(&wo[i*6],P,12);memcpy(&wo[i*6+3],O,12);V*v=&vb[i];float Q[3]={P[0]-fr->cam[0],P[1]-fr->cam[1],P[2]-fr->cam[2]};float z=dot3(Q,fr->f);if(z<1e-3f){v->iz=-1;anyn=1;continue;}alln=0;
      v->iz=1/z;v->x=cx+foc*dot3(Q,fr->r)*v->iz;v->y=cy-foc*dot3(Q,fr->u)*v->iz;for(int k=0;k<3;k++){v->n[k]=N[k];v->c[k]=M->c[i*3+k]*I->col[k];}
      if((I->flags&CAST)&&PL)lproj(P,0,v->s);else if(I->flags&CAST){v->s[0]=dot3(P,lr)*lsc+SM/2;v->s[1]=dot3(P,lu)*lsc+SM/2;v->s[2]=dot3(P,ld);}}
    if(alln)continue;
    if(I->flags&CAST)for(int i=0;i<M->nt;i++)tris(vb[M->t[i*3]].s,vb[M->t[i*3+1]].s,vb[M->t[i*3+2]].s);
    if(I->flags&SHONLY)continue; // casts a shadow, is never drawn
    uint16_t id=q+1;
    for(int i=0;i<M->nt;i++){V*a=&vb[M->t[i*3]],*b=&vb[M->t[i*3+1]],*c=&vb[M->t[i*3+2]];if(a->iz<0||b->iz<0||c->iz<0)continue;tri(a,b,c,id,-sg);}
    if(!(I->flags&NOINK)&&I->line>0){float w=I->line*lw/foc;
      for(int i=0;i<M->nv;i++){V*v=&vb[i];if(v->iz<0)continue;float*P=&wo[i*6],*O=&wo[i*6+3];float z=1/v->iz;float th=.72f+.45f*cl(-dot3(O,fr->L),0,1);float Q[3];for(int k=0;k<3;k++)Q[k]=P[k]+O[k]*w*z*th-fr->cam[k];float zz=dot3(Q,fr->f);if(zz<1e-3f){v->iz=-1;continue;}
        v->iz=1/zz;v->x=cx+foc*dot3(Q,fr->r)*v->iz;v->y=cy-foc*dot3(Q,fr->u)*v->iz;}
      for(int i=0;i<M->nt;i++){V*a=&vb[M->t[i*3]],*b=&vb[M->t[i*3+1]],*c=&vb[M->t[i*3+2]];if(a->iz<0||b->iz<0||c->iz<0)continue;tri(a,b,c,id|0x8000,sg);}}
  }
  int flat=hR>3e4f;
  for(int y=0;y<GH;y++)for(int x=0;x<GW;x++){
    int cov=0;for(int j=0;j<SS;j++)for(int i=0;i<SS;i++)cov+=ib[(long)(y*SS+j)*W+x*SS+i]!=0;
    float acc[3]={0,0,0},hv=0;float bg[3];int hb=0;
    // background color once per pixel
    #define RAY(X,Y,d,ln) float d[3];{float a=((X)-cx)/foc,b=-((Y)-cy)/foc;for(int k=0;k<3;k++)d[k]=fr->r[k]*a+fr->u[k]*b+fr->f[k];}float ln=sqrtf(dot3(d,d));
    #define HIT(d,T) {if(flat){T=d[1]<-1e-7f?-fr->cam[1]/d[1]:-1;if(T>0){float hx=fr->cam[0]+d[0]*T,hz=fr->cam[2]+d[2]*T;float sag=(hx*hx+hz*hz)/(2*hR);T=(-fr->cam[1]-sag)/d[1];if(T<0||sag>fr->cam[1]*8)T=-1;}}else{float o[3]={fr->cam[0],fr->cam[1]+hR,fr->cam[2]};float A=dot3(d,d),B=dot3(o,d),C=fr->cam[0]*fr->cam[0]+fr->cam[2]*fr->cam[2]+fr->cam[1]*fr->cam[1]+2*fr->cam[1]*hR;float D=B*B-A*C;T=(D>0&&-B>0)?(-B-sqrtf(D))/A:-1;}}
    if(cov<SS*SS){RAY(x*SS+SS*.5f,y*SS+SS*.5f,d,ln);float T;HIT(d,T);hb=1;
      float dn[3]={d[0]/ln,d[1]/ln,d[2]/ln};
      if(T>0){float P[3];for(int k=0;k<3;k++)P[k]=fr->cam[k]+d[k]*T;float N[3]={P[0]/hR,1+P[1]/hR,P[2]/hR};nrm(N);float cosv=fabsf(dot3(N,dn));
        float g[3]={0,0,0};if(fr->space<1)ground(P,T*ln,cosv,g);if(fr->space>0){float pg[3];planet(N,pg);if(fr->space<1)m3(g,pg,ss(.15f,.75f,fr->space));else memcpy(g,pg,12);}
        float sh=1;if(fabsf(P[0])<fr->ext&&fabsf(P[2])<fr->ext)sh=shad(P,.004f);
        float bl=0;if(fr->blob[3]>0){float dx=P[0]-fr->blob[0],dz=P[2]-fr->blob[1];bl=fr->blob[3]*expf(-(dx*dx+dz*dz)/(fr->blob[2]*fr->blob[2]));}
        float lit=sh*(1-.55f*bl);if(fr->space>0)lit*=mixf(1,ss(-.12f,.16f,dot3(N,fr->L)),ss(.3f,1,fr->space));
        float dk[3]={mixf(.52f,.20f,fr->space),mixf(.60f,.22f,fr->space),mixf(.78f,.42f,fr->space)};for(int k=0;k<3;k++)g[k]*=dk[k]+(1-dk[k])*lit;
        float fo=fogf(T,fr->space);float sk[3];float hd[3]={dn[0],-sinf(dip)+.012f,dn[2]};nrm(hd);if(fo>0){sky(hd,sk);m3(g,sk,fo);}
        if(fr->space>0){float rim=powf(1-cosv,3.5f)*.75f*fr->space*ss(-.2f,.5f,dot3(N,fr->L));float A[3]={150,214,255};m3(g,A,rim);}
        memcpy(bg,g,12);
        if(!flat){float o[3]={fr->cam[0],fr->cam[1]+hR,fr->cam[2]};float tb=-dot3(o,dn);float bx=o[0]+dn[0]*tb,by=o[1]+dn[1]*tb,bz=o[2]+dn[2]*tb;float bb=(hR-sqrtf(bx*bx+by*by+bz*bz))/(tb/fr->focal);if(bb<1){float s2[3];sky(dn,s2);m3(bg,s2,1-cl(bb,0,1));}}
      }else sky(dn,bg);}
    for(int j=0;j<SS;j++)for(int i=0;i<SS;i++){long k=(long)(y*SS+j)*W+x*SS+i;uint16_t id=ib[k];float c[3];
      if(!id){if(!hb){c[0]=c[1]=c[2]=0;}else memcpy(c,bg,12);}
      else{const Inst*I=&in[(id&0x7fff)-1];float z=1/zb[k];RAY(x*SS+i+.5f,y*SS+j+.5f,d,ln);
        if(!(I->flags&NOFOG)&&fr->space<1&&hb&&0){} 
        float P[3];for(int q=0;q<3;q++)P[q]=fr->cam[q]+d[q]*z;
        if(id&0x8000){c[0]=66*I->shade[0]+8;c[1]=40*I->shade[1]+6;c[2]=44*I->shade[2]+10;if(I->flags&FLAT){c[0]=60;c[1]=30;c[2]=34;}
          for(int q=0;q<3;q++)c[q]*=mixf(1,.45f,fr->dark);}
        else{float N[3]={nb[k*3]/32000.f,nb[k*3+1]/32000.f,nb[k*3+2]/32000.f};nrm(N);float dn[3]={d[0]/ln,d[1]/ln,d[2]/ln};float al[3]={cb[k*3],cb[k*3+1],cb[k*3+2]};
          if(I->flags&FLAT){memcpy(c,al,12);}
          else if(I->flags&GLOBE){float g[3];planet(N,g);float lit=ss(-.12f,.16f,dot3(N,fr->L)),dk[3]={.20f,.22f,.42f};float cv=fabsf(dot3(N,dn));for(int q=0;q<3;q++)c[q]=g[q]*(dk[q]+(1-dk[q])*lit);
            float rim=powf(1-cv,3.5f)*.75f*ss(-.2f,.5f,dot3(N,fr->L));float A[3]={150,214,255};m3(c,A,rim);}
          else{float Lv[3]={fr->L[0],fr->L[1],fr->L[2]};if(PL){float a[3]={PL[0]-P[0],PL[1]-P[1],PL[2]-P[2]};nrm(a);float w=(I->flags&SPOT)?0:.8f;for(int q=0;q<3;q++)Lv[q]=a[q]+Lv[q]*w;nrm(Lv);}
            float nl=dot3(N,Lv);float sh=1;if(!(I->flags&NOSHADOW)&&nl>-.1f){float Pb[3]={P[0]+N[0]*.018f,P[1]+N[1]*.018f,P[2]+N[2]*.018f};sh=PL&&(I->flags&SPOT)?shadsoft(Pb):shad(Pb,.006f);}
            if(PL&&(I->flags&SPOT)){float q[3]={P[0]-PL[0],P[1]-PL[1],P[2]-PL[2]};float z=dot3(q,ld),a=dot3(q,lr)/z,b=dot3(q,lu)/z;sh*=z>.05f?1-ss(fr->spot[0],fr->spot[1],sqrtf(a*a+b*b)):0;}
            float lit=ss(.02f,.11f,nl)*sh;float amb=.90f+.10f*N[1];
            for(int q=0;q<3;q++){float s=al[q]*I->shade[q]*amb;float l=al[q]*(1.0f+.05f*ss(.70f,.76f,nl));c[q]=mixf(s,l,lit);}
            float nv=cl(-dot3(N,dn),0,1);float rm=ss(.62f,.72f,1-nv)*I->rim*(.35f+.65f*lit)*ss(-.35f,.35f,N[1]+N[0]*-.4f);float rc[3]={255,252,236};m3(c,rc,cl(rm,0,1));
            if(I->spec>0){float hv3[3]={Lv[0]-dn[0],Lv[1]-dn[1],Lv[2]-dn[2]};nrm(hv3);float s=ss(.965f,.975f,dot3(N,hv3))*I->spec*sh;m3(c,rc,s);}
            if(I->flags&GLOSS){ // balloon skin: thin and bright in the middle, deep at the edge, light from below, a curved window and a dot
              float a=-dot3(N,dn),x=dot3(N,fr->r),y=dot3(N,fr->u),r=sqrtf(x*x+y*y),g=atan2f(y,x);float th[3]={al[0]*1.10f+22,al[1]*1.10f+22,al[2]*1.10f+22};m3(c,th,.38f*ss(.55f,.98f,a)*(.3f+.7f*lit));
              float bo[3]={al[0]*.9f+70,al[1]*.9f+62,al[2]*.9f+78};m3(c,bo,.50f*ss(.62f,.88f,r)*ss(-.15f,-.75f,y)*ss(1.f,.95f,r));
              float w=ss(.56f,.60f,r)*ss(.80f,.76f,r)*ss(1.80f,1.88f,g)*ss(2.75f,2.67f,g);float ex=x+.02f,ey=y-.68f;w=fmaxf(w,ss(.0075f,.0050f,ex*ex+ey*ey));float wh[3]={255,255,255};m3(c,wh,w*I->spec);}
            if(I->emis>0)m3(c,al,I->emis);
          }}
        if(!(I->flags&NOFOG)){float fo=fogf(z,fr->space);if(fo>0){float hd[3]={d[0]/ln,-sinf(dip)+.03f,d[2]/ln};nrm(hd);float sk[3];if(fo>.02f){sky(hd,sk);m3(c,sk,fo);}}}
        // ground in front of the object?
        float T;HIT(d,T);if(T>0&&T<z*.9995f&&!(I->flags&HERO)){if(hb)memcpy(c,bg,12);else{float P2[3];for(int q=0;q<3;q++)P2[q]=fr->cam[q]+d[q]*T;ground(P2,T*ln,.5f,c);}}
        else if(I->flags&HERO)hv+=1;
      }
      for(int q=0;q<3;q++)acc[q]+=c[q];}
    uint8_t*o=out+((long)y*GW+x)*3;for(int q=0;q<3;q++){float v=acc[q]/(SS*SS);o[q]=v<0?0:v>255?255:(uint8_t)(v+.5f);}
    if(hero)hero[(long)y*GW+x]=(uint8_t)(hv*255/(SS*SS));
  }
}
