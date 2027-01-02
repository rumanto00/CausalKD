#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#define MAXB 512
typedef struct{int n[4];float*W[3],*b[3];}Net;
static float A[MAXB*128] __attribute__((aligned(64))),B[MAXB*128] __attribute__((aligned(64)));
static void layer(const float*restrict x,int B0,int d,int h,const float*restrict W,const float*restrict b,float*restrict y,int relu){
 for(int s=0;s<B0;s++){float*restrict o=y+s*h;const float*xi=x+s*d;for(int j=0;j<h;j++)o[j]=b[j];
  for(int i=0;i<d;i++){float v=xi[i];const float*restrict w=W+i*h;for(int j=0;j<h;j++)o[j]+=v*w[j];}
  if(relu)for(int j=0;j<h;j++)o[j]=o[j]>0?o[j]:0;}}
__attribute__((noinline)) void fwd(const Net*N,const float*x,int b,float*y){layer(x,b,N->n[0],N->n[1],N->W[0],N->b[0],A,1);layer(A,b,N->n[1],N->n[2],N->W[1],N->b[1],B,1);layer(B,b,N->n[2],N->n[3],N->W[2],N->b[2],y,0);}
static int cmp(const void*a,const void*b){double x=*(double*)a,y=*(double*)b;return(x>y)-(x<y);}
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e9+t.tv_nsec;}
int main(int c,char**v){FILE*f=fopen(v[1],"rb");Net N;if(fread(N.n,4,4,f)!=4)return 2;long p=0;for(int k=0;k<3;k++){int d=N.n[k],h=N.n[k+1];p+=d*h+h;N.W[k]=aligned_alloc(64,(d*h*4+63)/64*64);N.b[k]=aligned_alloc(64,(h*4+63)/64*64);if(fread(N.W[k],4,d*h,f)!=(size_t)d*h||fread(N.b[k],4,h,f)!=(size_t)h)return 2;}
 int O=N.n[3],D=N.n[0];float*x=aligned_alloc(64,MAXB*D*4+64),*r=malloc(MAXB*O*4),*y=aligned_alloc(64,MAXB*O*4+64);if(fread(x,4,MAXB*D,f)!=(size_t)MAXB*D||fread(r,4,MAXB*O,f)!=(size_t)MAXB*O)return 2;fclose(f);
 if(c>2&&!strcmp(v[2],"corrupt"))N.W[1][5]+=1.f;
 fwd(&N,x,MAXB,y);double e=0,m=0;for(int i=0;i<MAXB*O;i++){e=fmax(e,fabs(y[i]-r[i]));m=fmax(m,fabs(r[i]));}
 int ok=e<=1e-4*m;printf("CHECK %s params %ld maxerr %.2e max %.2e %s\n",v[1],p,e,m,ok?"MATCH":"MISMATCH");if(!ok)return 1;if(c>2)return 0;
 int bs[]={1,8,64,512};static double T[20000];volatile float sink=0;
 double t0=1e18;for(int i=0;i<10000;i++){double a=now(),b=now();if(b-a<t0)t0=b-a;}
 for(int q=0;q<4;q++){int b=bs[q],R=b==512?2000:20000;for(int i=0;i<2000;i++){fwd(&N,x+(b<512?(i*b%(512-b+1))*D:0),b,y);sink+=y[0];}
  for(int i=0;i<R;i++){const float*xx=x+(b<512?(i*b%(512-b+1))*D:0);double a=now();fwd(&N,xx,b,y);T[i]=now()-a;sink+=y[0];}
  qsort(T,R,sizeof(double),cmp);printf("TIME %s batch %d median_ns %.0f p99_ns %.0f clock_ns %.0f\n",v[1],b,T[R/2],T[(int)(R*.99)],t0);}
 return 0;}
