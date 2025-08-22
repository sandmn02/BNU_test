#ifndef BACKEND_HPP
#define BACKEND_HPP
class CBackend {
    public:
    
        void softmax(float* x, int size);
        void matmul(float* xout, float* x, float* w, int n, int d);
        void rmsnorm(float* o, float* x, float* weight, int size);
        void axpy(float *y, float *x, float factor, int dim);
        void dot(float *y, float *x1, float*x2, int dim);
        void ropeEncoding(float *q, float *k, int headSize, int position, int dim, int kvDim);
        void gemvQkSeq(float *q, float *key, float *att, int pos, int kvDim, int headSize);
        void weightedV(float *xb, float *value, float *att, int pos, int kvDim, int headSize);
        void swiGLLUFunc(float *hb, float *hb2, int hiddenDim);
        CBackend();
        ~CBackend() ;
        
    };

#endif

