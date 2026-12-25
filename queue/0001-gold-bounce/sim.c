#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define W 1080
#define H 1920
#define SUB 16
#define FPS 30
#define MAXN 4096
#define RR 430.f
#define GR 36.f
#define SR 8.3f
#define CX 540.f
#define CY 1010.f
#define G 1500.
#define POST (int)(3.8*FPS*SUB)
static float px[MAXN],py[MAXN],vx[MAXN],vy[MAXN];static int gen[MAXN];
static float buf[H][W][3];static double acc[H][W][3];static unsigned char out[H][W][3];
static float *gx,*gy;static int hitstep[16];static int T,TB;
static double rnd(){return rand()/(double)RAND_MAX;}
static int path(double x,double y,double u,double v,int store,double*mn,double*mx){
  double dt=1./(FPS*SUB),R=RR-GR-4;int h=0,last=0;*mn=9;*mx=0;
  for(int s=0;s<20*FPS*SUB;s++){ if(store){gx[s]=x;gy[s]=y;}
    v+=G*dt;x+=u*dt;y+=v*dt;double r=hypot(x,y);
    if(r>R){double nx=x/r,ny=y/r,d=u*nx+v*ny;if(d>0){u-=2*d*nx;v-=2*d*ny;
      double g=(s-last)*dt;if(g<*mn)*mn=g;if(g>*mx)*mx=g;last=s;if(store)hitstep[h]=s;h++;if(d<350)*mn=0;
      if(h==12)return s;} x=nx*R;y=ny*R;}}
  return -1;}
static inline void put(int x,int y,float a,const float*c,int add){ if(x<0||y<0||x>=W||y>=H||a<=0)return;float*p=buf[y][x];
  for(int k=0;k<3;k++)p[k]=add?p[k]+c[k]*a:p[k]*(1-a)+c[k]*a;}
static void disc(float x,float y,float r,const float*c,float al){
  for(int j=floorf(y-r-1);j<=y+r+1;j++)for(int i=floorf(x-r-1);i<=x+r+1;i++){float d=r+.5f-hypotf(i-x,j-y);if(d>1)d=1;if(d>0)put(i,j,d*al,c,0);}}
static void glow(float x,float y,float r,const float*c,float al){
  for(int j=y-r;j<=y+r;j++)for(int i=x-r;i<=x+r;i++){float d=1-hypotf(i-x,j-y)/r;if(d>0)put(i,j,d*d*al,c,1);}}
static void hsv(float h,float s,float v,float*c){h=fmodf(h,1)*6;int i=h;float f=h-i,p=v*(1-s),q=v*(1-s*f),t=v*(1-s*(1-f));
 float m[6][3]={{v,t,p},{q,v,p},{p,v,t},{p,q,v},{t,p,v},{v,p,q}};memcpy(c,m[i%6],12);}
static void ringpix(const float*c,float al,float sweep,float ox,float oy,float g){
  for(int j=CY-RR-60;j<CY+RR+60;j++)for(int i=CX-RR-60;i<CX+RR+60;i++){float dx=i-CX-ox,dy=j-CY-oy,r=hypotf(dx,dy),e=fabsf(r-RR-3);if(e>50)continue;
    if(sweep<1){float a=atan2f(dx,-dy);if(a<0)a+=6.2831853f;if(a>sweep*6.2831853f)continue;}
    float d=4.5f+.5f-e;if(d>1)d=1;put(i,j,d*al,c,0);float q=1-e/50;put(i,j,q*q*g*al,c,1);}}
int main(int ac,char**av){
  srand(77);gx=calloc(30*FPS*SUB,4);gy=calloc(30*FPS*SUB,4);
  double best=-1,bx=0,by=0,bu=0,bv=0,mn,mx;
  for(int k=0;k<400000;k++){double x=(rnd()-.5)*300,y=(rnd()-.5)*300,u=(rnd()-.5)*1800,v=(rnd()-.5)*1800;int s=path(x,y,u,v,0,&mn,&mx);
    if(s<0||mx>1.45)continue;double sc=mn;if(sc>best){best=sc;bx=x;by=y;bu=u;bv=v;}}
  TB=path(bx,by,bu,bv,1,&mn,&mx);fprintf(stderr,"mn %f mx %f burst %f\n",mn,mx,TB/480.);
  TB++;T=TB+POST;T=(T+SUB-1)/SUB*SUB;int n0=T-TB;
  double dt=1./(FPS*SUB),x0=gx[TB-1],y0=gy[TB-1],u0=-x0*1.0,v0=-500,TT=n0*dt;
  for(int s=TB;s<T;s++){double t=(double)(s-TB+1)/(n0+1),a=t*t,b=a*t;
    double h0=2*b-3*a+1,h1=b-2*a+t,h2=-2*b+3*a,h3=b-a;
    gx[s]=h0*x0+h1*TT*u0+h2*bx+h3*TT*bu;gy[s]=h0*y0+h1*TT*v0+h2*by+h3*TT*bv;}
  FILE*ev=fopen("events.txt","w");
  int n=0,hi=0,cnt=1,F=T/SUB;double flash=0,lastR=0;int broke=0;
  static int head[64][100],nxt[MAXN];int pf=ac>1;
  float gold[3]={255,205,60},white[3]={255,255,255};
  for(int f=0;f<F;f++){int want=1;if(pf){want=0;for(int k=1;k<ac;k++)if(atoi(av[k])==f||(atoi(av[k])<0&&f==F-1))want=1;}
    memset(acc,0,sizeof acc);double imp=0;
    for(int q=0;q<SUB;q++){int s=f*SUB+q;
      float X=gx[s],Y=gy[s];int p=(s+T-1)%T;float GVX=(X-gx[p])/dt,GVY=(Y-gy[p])/dt;
      double since=(s-TB)*dt;double sd=dt;if(broke&&since<.55)sd=dt*.3;
      float g=broke?2000:1100;
      for(int i=0;i<n;i++){vy[i]+=g*sd;px[i]+=vx[i]*sd;py[i]+=vy[i]*sd;}
      for(int it=0;it<3;it++){
        memset(head,-1,sizeof head);
        for(int i=0;i<n;i++){int a=(px[i]+540)/18,b=(py[i]+1100)/22;if(a<0||a>63||b<0||b>99){nxt[i]=-2;continue;}nxt[i]=head[a][b];head[a][b]=i;}
        for(int i=0;i<n;i++){if(nxt[i]==-2)continue;int a=(px[i]+540)/18,b=(py[i]+1100)/22;
          for(int c=a-1;c<=a+1;c++)for(int d=b-1;d<=b+1;d++){if(c<0||c>63||d<0||d>99)continue;
            for(int j=head[c][d];j>=0;j=nxt[j])if(j<i){float dx=px[i]-px[j],dy=py[i]-py[j],r2=dx*dx+dy*dy;if(r2>=4*SR*SR)continue;
              float r=sqrtf(r2)+1e-4f,nx=dx/r,ny=dy/r,o=(2*SR-r)*.5f;if(o>1.2f)o=1.2f;o*=.8f;
              px[i]+=nx*o;py[i]+=ny*o;px[j]-=nx*o;py[j]-=ny*o;
              float vr=(vx[i]-vx[j])*nx+(vy[i]-vy[j])*ny;if(vr<0){float J=-vr*.5f*1.75f;if(it)J=-vr*.5f;vx[i]+=J*nx;vy[i]+=J*ny;vx[j]-=J*nx;vy[j]-=J*ny;if(vr<-120)imp+=1;}}}}
        for(int i=0;i<n;i++){float dx=px[i]-X,dy=py[i]-Y,r=hypotf(dx,dy)+1e-4f;
          if(r<GR+SR){float nx=dx/r,ny=dy/r;float o=GR+SR-r;px[i]+=nx*o;py[i]+=ny*o;float vr=(vx[i]-GVX)*nx+(vy[i]-GVY)*ny;if(vr<0){vx[i]-=1.5f*vr*nx;vy[i]-=1.5f*vr*ny;}}
          if(!broke){r=hypotf(px[i],py[i]);if(r>RR-SR-2){float nx=px[i]/r,ny=py[i]/r;px[i]=nx*(RR-SR-2);py[i]=ny*(RR-SR-2);float vr=vx[i]*nx+vy[i]*ny;if(vr>0){vx[i]-=1.85f*vr*nx;vy[i]-=1.85f*vr*ny;if(vr>150)imp+=2;}}}}
      }
      for(int i=0;i<n;i++){float v=hypotf(vx[i],vy[i]);if(v>1700){vx[i]*=1700/v;vy[i]*=1700/v;}}
      if(hi<12&&s==hitstep[hi]){ int m=n;
        for(int i=0;i<=m&&n<MAXN-1;i++){float ax,ay,au,av2;if(i==m){float r=hypotf(X,Y);ax=X-X/r*(GR+SR);ay=Y-Y/r*(GR+SR);au=-X/r*700+(rnd()-.5)*500;av2=-Y/r*700+(rnd()-.5)*300;}
          else{double th=rnd()*6.283;ax=px[i]+cos(th)*SR;ay=py[i]+sin(th)*SR;au=vx[i]+cos(th)*260;av2=vy[i]+sin(th)*260-120;vx[i]-=cos(th)*260;vy[i]-=sin(th)*260+120;}
          px[n]=ax;py[n]=ay;vx[n]=au;vy[n]=av2;gen[n]=hi;n++;}
        hi++;cnt=n+1;flash=1;fprintf(ev,"hit %f %d\n",s*dt,cnt);
        if(hi==12){broke=1;for(int i=0;i<n;i++){float r=hypotf(px[i],py[i])+1;double k=(200+900*r/RR)*(.6+.8*rnd());vx[i]+=px[i]/r*k;vy[i]+=py[i]/r*k-250;}}
      }
      flash*=exp(-dt*7);
      if(want&&q%2==1){
        float bg[3]={11,12,22};for(int j=0;j<H;j++)for(int i=0;i<W;i++)memcpy(buf[j][i],bg,12);
        float ox=0,oy=0;if(broke&&since<.6){double a=22*exp(-since*6);ox=a*sin(since*90);oy=a*cos(since*77);}
        else if(!broke){ox=X/RR*9*flash;oy=Y/RR*9*flash;if(hi>=10){ox+=sin(s*.5)*(hi-9)*1.2;oy+=cos(s*.61)*(hi-9)*1.2;}}
        float heat=hi<6?0:(hi-6)/5.f;if(heat>1)heat=1;float rc[3]={200+55*heat,215-150*heat,255-200*heat},nc[3]={200,215,255};
        if(!broke)ringpix(rc,1,1,ox,oy,.18+.5*flash+.25*heat);
        else{double left=(T-1-s)*dt;double sw=1-(left-.15)/1.0;if(sw>1)sw=1;if(sw>0)ringpix(nc,1,sw,0,0,.18);
          if(since<2.2)for(int k=0;k<22;k++){float a0=k*6.2832/22;double st=since<.55?since*.3:since-.385;
            float sp=650+((k*37)%11)*55,mx2=cosf(a0+.14)*sp*st,my2=sinf(a0+.14)*sp*st+1000*st*st-150*st,ro=(((k*53)%9)-4)*1.1*st;
            float ccx=cosf(a0+.14)*RR,ccy=sinf(a0+.14)*RR;
            for(int m=0;m<=40;m++){float a=a0+m*.27/40,lx=cosf(a)*RR-ccx,ly=sinf(a)*RR-ccy;disc(CX+ccx+mx2+lx*cosf(ro)-ly*sinf(ro)+ox,CY+ccy+my2+lx*sinf(ro)+ly*cosf(ro)+oy,5,rc,1);}}
          if(since<.35){float a=(1-since/.35);for(int j=0;j<H;j++)for(int i=0;i<W;i++)for(int k=0;k<3;k++)buf[j][i][k]+=70*a*a;}}
        for(int k=26;k>0;k--){int ss=((s-k*10)%T+T)%T;disc(CX+gx[ss]+ox,CY+gy[ss]+oy,GR*(1-k/27.f),gold,.10);}
        for(int i=0;i<n;i++){float c[3];hsv(.50f+gen[i]*.045f,.68f,255,c);float x=CX+px[i]+ox,y=CY+py[i]+oy;if(y>H+20)continue;disc(x,y,SR,c,1);disc(x-2.4,y-2.6,2.2,white,.55);}
        glow(CX+X+ox,CY+Y+oy,120,gold,.38);disc(CX+X+ox,CY+Y+oy,GR,gold,1);disc(CX+X-11+ox,CY+Y-12+oy,8,white,.75);
        for(int j=0;j<H;j++)for(int i=0;i<W;i++)for(int k=0;k<3;k++){float v=buf[j][i][k];acc[j][i][k]+=v>255?255:v;}
      }}
    if(broke&&(f*SUB-TB)*dt>.3){cnt=1;for(int i=0;i<n;i++)if(fabsf(px[i])<540+SR&&py[i]+CY<H+SR)cnt++;}
    fprintf(ev,"f %d %d %d %.0f\n",f,cnt,broke,imp);
    if(want){for(int j=0;j<H;j++)for(int i=0;i<W;i++)for(int k=0;k<3;k++)out[j][i][k]=acc[j][i][k]*.125+.5;fwrite(out,1,sizeof out,stdout);}
  }
  fclose(ev);fprintf(stderr,"frames %d last count %d\n",F,cnt);}
