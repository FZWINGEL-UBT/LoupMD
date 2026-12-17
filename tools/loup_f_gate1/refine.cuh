#pragma once
// Local refinement of projected moments before invariant compression, inspired
// by DeepTensorMoment (https://arxiv.org/abs/2611.40243). Here the two learned
// products share the same inputs and a smooth degree-one growth bound. Use
// q_project rather than eval_sh2_num: the projected vector is NOT unit length.
// Strides index magnetic components; each lane owns one independent channel.
template<bool Reverse, int V, int Q, class T>
__device__ __forceinline__ void refine_channel(const typename ScalarOf<T>::type* gain,
        T* v, T* q, T* hv=nullptr, T* hq=nullptr, typename ScalarOf<T>::type* grad=nullptr) {
    using R = typename ScalarOf<T>::type;
    T x[3], y[5], yx[3], xx[5], norm(R(1));
    #pragma unroll
    for (int d=0;d<3;++d) { x[d]=v[V*d]; norm+=x[d]*x[d]; }
    #pragma unroll
    for (int d=0;d<5;++d) { y[d]=q[Q*d]; norm+=y[d]*y[d]; }
    q_apply(y,x,yx);
    q_project(x,x,xx);
    const T inv=num_rsqrt(norm), a=gain[0]*inv, b=gain[1]*inv;
    if constexpr (!Reverse) {
        #pragma unroll
        for (int d=0;d<3;++d) v[V*d]+=a*yx[d];
        #pragma unroll
        for (int d=0;d<5;++d) q[Q*d]+=b*xx[d];
    } else {
        T u[3], h[5], yu[3], hx[3], ux[5], da(R(0)), db(R(0));
        #pragma unroll
        for (int d=0;d<3;++d) { u[d]=hv[V*d]; da+=u[d]*yx[d]; }
        #pragma unroll
        for (int d=0;d<5;++d) { h[d]=hq[Q*d]; db+=h[d]*xx[d]; }
        if (grad) {
            atomic_add_pgrad(grad,da*inv);
            atomic_add_pgrad(grad+1,db*inv);
        }
        q_apply(y,u,yu);
        q_apply(h,x,hx);
        q_project(u,x,ux);
        const T scale=(a*da+b*db)*inv*inv;
        #pragma unroll
        for (int d=0;d<3;++d) hv[V*d]+=a*yu[d]+R(2)*b*hx[d]-scale*x[d];
        #pragma unroll
        for (int d=0;d<5;++d) hq[Q*d]+=a*ux[d]-scale*y[d];
    }
}
