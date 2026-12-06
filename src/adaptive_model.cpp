#include <cmath>
#include <vector>
#include <algorithm>
// Numerical algorithm retained from the archived implementation.
// The export macro below only makes the shared-library entry point portable.
#if defined(_WIN32)
# define ADAPTIVE_EXPORT __declspec(dllexport)
#else
# define ADAPTIVE_EXPORT
#endif
extern "C" {
ADAPTIVE_EXPORT void simulate_adaptive(double* phi, double* weights, int N, double alpha, double* beta, double* eps, double h, int steps, int stride, double* out) {
 const int M=N+N*N;
 std::vector<double> y(M),z(M),a(M),b(M),c(M),d(M),sn(N),cs(N),sb(N),cb(N);
 for(int i=0;i<N;i++){y[i]=phi[i];sb[i]=sin(beta[i]);cb[i]=cos(beta[i]);}
 for(int i=0;i<N*N;i++)y[N+i]=weights[i];
 auto rhs=[&](std::vector<double>& x,std::vector<double>& r){
   for(int i=0;i<N;i++){sn[i]=sin(x[i]);cs[i]=cos(x[i]);}
   const double sa=sin(alpha),ca=cos(alpha);
   for(int i=0;i<N;i++){
     double v=0;
     for(int j=0;j<N;j++){
       int k=i*N+j;
       if(i==j){r[N+k]=0;continue;}
       double sd=sn[i]*cs[j]-cs[i]*sn[j];
       double cd=cs[i]*cs[j]+sn[i]*sn[j];
       v+=x[N+k]*(sd*ca+cd*sa);
       r[N+k]=-eps[k]*(sd*cb[j]+cd*sb[j]+x[N+k]);
     }
     r[i]=-v/N;
   }
 };
 for(int i=0;i<N;i++)out[i]=y[i];
 int row=1;
 for(int s=1;s<=steps;s++){
   rhs(y,a);for(int k=0;k<M;k++)z[k]=y[k]+h*.5*a[k];
   rhs(z,b);for(int k=0;k<M;k++)z[k]=y[k]+h*.5*b[k];
   rhs(z,c);for(int k=0;k<M;k++)z[k]=y[k]+h*c[k];
   rhs(z,d);for(int k=0;k<M;k++)y[k]+=h*(a[k]+2*b[k]+2*c[k]+d[k])/6;
   if(s%stride==0){for(int i=0;i<N;i++)out[row*N+i]=y[i];row++;}
 }
 for(int i=0;i<N;i++)phi[i]=y[i];
 for(int i=0;i<N*N;i++)weights[i]=y[N+i];
}
}
