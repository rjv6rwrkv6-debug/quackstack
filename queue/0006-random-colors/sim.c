// 512 balls double on every gold bounce to 8,192, get stirred, and come to rest. Deterministic.
// ./sim                 dry run: writes rest.bin (where every ball is at the moment of rest) and events.txt
// ./sim colors.bin [f]  same run, painted: raw rgb24 frames on stdout (all, or only the frames listed)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define W 1080
#define H 1920
#define FPS 30
#define SUB 16
#define N0 512
#define NMAX 8192
#define SR 7.75f
#define PRE 18
static float px[NMAX],py[NMAX],vx[NMAX],vy[NMAX],qx[NMAX],qy[NMAX];static int n=0;
static unsigned char col[NMAX][3];static float buf[H][W][3],acc[H][W][3];static unsigned char out[H][W*3];
static double rnd(){return rand()/(RAND_MAX+1.);}
#define CS 16
#define GWD (W/CS+3)
#define GHT 190
static int head[GHT][GWD],nx_[NMAX];
// clock, seconds
#define NB 4
static const double HB[NB+1]={.40,1.10,1.75,2.30,3.35};   // bounces; the last entry is the plunge
#define ST0 3.35
#define ST1 7.65
#define REST 9.80
#define OPEN 11.60
#define TEND 12.8
static float level(int m){return m*3.14159f*SR*SR/(.86f*W);}
static float grad_(int k){return 62+10*k;}
static void gold(double t,float*x,float*y,float*r){   // where the gold ball is
  static const float X[NB+1]={330,790,270,740,540};
  if(t<HB[0]){double a=HB[0]-t;*r=grad_(0);*x=300-(-a)*-260;*y=H-level(N0)-*r-10-0+-(1500*a*a*.0)-2100*a*a*.9-420*a;return;}
  for(int k=0;k<NB;k++)if(t<HB[k+1]){double T=HB[k+1]-HB[k],u=(t-HB[k])/T;float ya=H-level(N0<<(k?k:0))-grad_(k)-10,yb=H-level(N0<<(k+1))-grad_(k+1)-10;if(k==NB-1)yb=300;
      float hp=k==NB-1?260:420+40*k;hp=fminf(hp,yb-120);if(hp<120)hp=120;*x=X[k]+(X[k+1]-X[k])*u;*y=ya+(yb-ya)*u-4*hp*u*(1-u);*r=grad_(k)+9*fmin(1,u*5);return;}
  if(t<ST1){double u=(t-ST0)/(ST1-ST0);double e=u<.12?u/.12:1;e=e*e*(3-2*e);double an=-1.5708+(t-ST0)*8.6;double k=.5+.5*sin((t-ST0)*2.15+.4);float cx=540+(330-120*k)*cos(an),cy=1090+(640-250*k)*sin(an);
      float o=u>.90?(u-.90)/.10:0;*x=(1-e)*540+e*cx;*y=(1-e)*300+e*cy;*y=*y*(1-o*o)+(-260)*o*o;*r=103+22*e;return;}
  if(t>TEND-PRE/(double)FPS){gold(t-TEND,x,y,r);return;}
  *x=540;*y=-400;*r=100;}
static void grid(){memset(head,-1,sizeof head);for(int i=0;i<n;i++){int a=(int)(px[i]/CS)+1,b=(int)((py[i]+900)/CS)+1;if(a<0)a=0;if(a>=GWD)a=GWD-1;if(b<0)b=0;if(b>=GHT)b=GHT-1;nx_[i]=head[b][a];head[b][a]=i;}}
static double hitE;
static void step(double t,double dt,int open){
  float gx,gy,gr,hx,hy,hr;gold(t,&gx,&gy,&gr);gold(t-dt,&hx,&hy,&hr);
  for(int i=0;i<n;i++){vy[i]+=2300*dt;qx[i]=px[i];qy[i]=py[i];px[i]+=vx[i]*dt;py[i]+=vy[i]*dt;}
  for(int it=0;it<3;it++){grid();
    for(int b=0;b<GHT;b++)for(int a=0;a<GWD;a++)for(int i=head[b][a];i>=0;i=nx_[i])
      for(int d=0;d<5;d++){static const int A[5]={0,1,-1,0,1},B[5]={0,0,1,1,1};int c=a+A[d],e=b+B[d];if(c<0||c>=GWD||e>=GHT)continue;
        for(int j=d?head[e][c]:nx_[i];j>=0;j=nx_[j]){float dx=px[i]-px[j],dy=py[i]-py[j],r2=dx*dx+dy*dy;if(r2>=4*SR*SR)continue;float r=sqrtf(r2)+1e-4f,o=(2*SR-r)*.5f;if(o>1.1f)o=1.1f;dx*=o/r;dy*=o/r;px[i]+=dx;py[i]+=dy;px[j]-=dx;py[j]-=dy;}}
    for(int i=0;i<n;i++){float dx=px[i]-gx,dy=py[i]-gy,r2=dx*dx+dy*dy,R=gr+SR;if(r2<R*R){float r=sqrtf(r2)+1e-4f;px[i]=gx+dx/r*R;py[i]=gy+dy/r*R;}
      if(px[i]<SR)px[i]=SR;if(px[i]>W-SR)px[i]=W-SR;if(!open&&py[i]>H-SR)py[i]=H-SR;}}
  double E=0;for(int i=0;i<n;i++){vx[i]=(px[i]-qx[i])/dt*.9992f;vy[i]=(py[i]-qy[i])/dt*.9992f;float v=hypotf(vx[i],vy[i]);if(v>2600){vx[i]*=2600/v;vy[i]*=2600/v;}E+=v>60?v:0;}hitE+=E/SUB;}
static void rain(){for(int i=0;i<N0;i++){px[i]=60+960*rnd();py[i]=-20-1500*rnd();vx[i]=(rnd()-.5)*500;vy[i]=500+500*rnd();}n=N0;}
static void ball(float x,float y,float r,const float*c,float shine){
  for(int j=floorf(y-r-1);j<=y+r+1;j++){if(j<0||j>=H)continue;for(int i=floorf(x-r-1);i<=x+r+1;i++){if(i<0||i>=W)continue;float dx=(i+.5f-x)/r,dy=(j+.5f-y)/r,d2=dx*dx+dy*dy,a=(1-sqrtf(d2))*r+.5f;if(a<=0)continue;if(a>1)a=1;
      float l=.80f-.30f*dy-.16f*dx-.26f*d2*d2+.10f;float hx=dx+.34f,hy=dy+.38f,s=1-(hx*hx+hy*hy)/.075f;s=s>0?s*shine:0;float*p=buf[j][i];for(int k=0;k<3;k++){float v=c[k]*l;if(v>255)v=255;v+=(255-v)*s;p[k]+=(v-p[k])*a;}}}}
int main(int ac,char**av){
  srand(11);int paint=ac>1;if(paint){FILE*f=fopen(av[1],"rb");if(fread(col,3,NMAX,f)!=NMAX)return 2;fclose(f);}
  FILE*ev=paint?0:fopen("events.txt","w");int F=(int)(TEND*FPS+.5);double dt=1./(FPS*SUB);rain();
  // the last half second of the film already shows the next rain falling in: same numbers, drawn twice
  static float rx[PRE][SUB][N0],ry[PRE][SUB][N0];
  for(int f=0;f<PRE;f++)for(int q=0;q<SUB;q++){step((f-PRE)/(double)FPS+q*dt,dt,0);memcpy(rx[f][q],px,4*N0);memcpy(ry[f][q],py,4*N0);}
  int k=0;double flash=0;
  for(int f=0;f<F;f++){int want=paint&&ac==2;for(int a=2;a<ac;a++)if(atoi(av[a])==f)want=1;memset(acc,0,sizeof acc);hitE=0;
    for(int q=0;q<SUB;q++){double t=f/(double)FPS+q*dt;
      if(k<NB&&t>=HB[k]){float gx,gy,gr;gold(t,&gx,&gy,&gr);int m=n;for(int i=0;i<m;i++){double a=rnd()*6.283;px[n]=px[i]+cos(a)*SR;py[n]=py[i]+sin(a)*SR;float d=hypotf(px[i]-gx,py[i]-gy),p=520*exp(-d/700);
            vx[n]=vx[i]+cos(a)*260+(px[i]-gx)/d*p;vy[n]=vy[i]-300-p*rnd()*1.6;vx[i]-=cos(a)*260;vy[i]-=200+p*rnd()*1.4;n++;}
          k++;flash=1;if(ev)fprintf(ev,"hit %f %d\n",t,n);}
      step(t,dt,t>=OPEN);flash*=exp(-dt*7);
      if(want&&q>=8){float big=n<=512?4.5f:n<=1024?3.f:n<=2048?1.2f:0;for(int j=0;j<H;j++)for(int i=0;i<W;i++){float g=j/(float)H;buf[j][i][0]=20+10*g;buf[j][i][1]=19+8*g;buf[j][i][2]=40+16*g;}
        float s=flash*9,ox=s*sin(t*97),oy=s*cos(t*83),c[3];float gx,gy,gr;gold(t,&gx,&gy,&gr);
        for(int i=0;i<n;i++){if(py[i]<-10||py[i]>H+10)continue;c[0]=col[i][0];c[1]=col[i][1];c[2]=col[i][2];ball(px[i]+ox,py[i]+oy,SR+.55f+big,c,.42f);}
        if(f>=F-PRE)for(int i=0;i<N0;i++){c[0]=col[i][0];c[1]=col[i][1];c[2]=col[i][2];ball(rx[f-F+PRE][q][i],ry[f-F+PRE][q][i],SR+5.05f,c,.42f);}
        for(int j=gy-gr*2;j<=gy+gr*2;j++)if(j>=0&&j<H)for(int i=gx-gr*2;i<=gx+gr*2;i++)if(i>=0&&i<W){float d=1-hypotf(i-gx,j-gy)/(gr*2);if(d>0){float a=d*d*.55f;buf[j][i][0]+=(255-buf[j][i][0])*a;buf[j][i][1]+=(200-buf[j][i][1])*a;buf[j][i][2]+=(70-buf[j][i][2])*a;}}
        c[0]=255;c[1]=196;c[2]=44;ball(gx+ox,gy+oy,gr,c,.95f);for(int j=0;j<H;j++)for(int i=0;i<W;i++)for(int z=0;z<3;z++)acc[j][i][z]+=buf[j][i][z]*.125f;}}
    if(ev)fprintf(ev,"f %d %d %.0f\n",f,n,hitE);
    if(!paint&&(f==(int)(REST*FPS)||f==(int)(3.3*FPS))){FILE*r=fopen(f>200?"rest.bin":"noise.bin","wb");fwrite(px,4,NMAX,r);fwrite(py,4,NMAX,r);fclose(r);}
    if(want){for(int j=0;j<H;j++)for(int i=0;i<W*3;i++){float v=((float*)acc[j])[i];out[j][i]=v>255?255:v+.5f;}fwrite(out,1,sizeof out,stdout);}}
  if(ev)fclose(ev);return 0;}
