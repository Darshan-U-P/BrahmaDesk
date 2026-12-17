#pragma once
#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#define BHRAMA_QUANT __host__ __device__ __forceinline__
#else
#define BHRAMA_QUANT inline
#endif

namespace bhrama::quant {
struct Layout { int width, bytes; };

BHRAMA_QUANT Layout layout(int type) {
    switch(type) {
        case 3:  return {32,20};   // Q4_1
        case 6:  return {32,22};   // Q5_0
        case 7:  return {32,24};   // Q5_1
        case 10: return {256,84};  // Q2_K
        case 11: return {256,110}; // Q3_K
        case 13: return {256,176}; // Q5_K
        case 15: return {256,292}; // Q8_K
        case 39: return {32,17};   // MXFP4
        default: return {0,0};
    }
}

BHRAMA_QUANT float as_float(uint32_t bits) {
    float f;
    memcpy(&f,&bits,sizeof(f));
    return f;
}

// Decode a single element within a packed block. Read bytes to allow unaligned rows.
template<class Half>
BHRAMA_QUANT float element(int type,const uint8_t* b,int i,Half fp16) {
    if(type==39) {
        constexpr int values[]={0,1,2,3,4,6,8,12};
        int code=(b[1+i%16]>>(4*(i/16)))&15;
        uint32_t exponent=b[0];
        float scale=as_float(exponent<2 ? 0x00200000u<<exponent : (exponent-1)<<23);
        return scale*((code&8) ? -values[code&7] : values[code&7]);
    }
    if(type==15) {
        float scale;
        memcpy(&scale,b,4);
        return scale*static_cast<int8_t>(b[4+i]);
    }
    if(type==10 || type==11) {
        int group=i/16;
        int offset=(i/128)*32+i%32, shift=2*((i/32)%4);
        if(type==10) {
            int q=(b[16+offset]>>shift)&3;
            return fp16(b+80)*(b[group]&15)*q - fp16(b+82)*(b[group]>>4);
        }
        int lo=(b[96+group%8]>>(4*(group/8)))&15;
        int hi=(b[104+group%4]>>(2*(group/4)))&3;
        int scale=(lo+16*hi)-32;
        int q=((b[32+offset]>>shift)&3)-((b[i%32]&(1<<(i/32))) ? 0 : 4);
        return fp16(b+108)*scale*q;
    }
    if(type==13) {
        const uint8_t* s=b+4;
        int g=i/32;
        int scale=g<4 ? s[g]&63 : (s[g+4]&15)|((s[g-4]>>6)<<4);
        int minimum=g<4 ? s[g+4]&63 : (s[g+4]>>4)|((s[g]>>6)<<4);
        int lo=(b[48+32*(g/2)+i%32]>>(4*(g%2)))&15;
        int hi=(b[16+i%32]>>g)&1;
        return fp16(b)*scale*(lo+16*hi)-fp16(b+2)*minimum;
    }
    const int offset=type==3 ? 4 : type==6 ? 6 : 8;
    int q=(b[offset+i%16]>>(4*(i/16)))&15;
    if(type!=3) q+=16*((b[offset-4+i/8]>>(i%8))&1);
    return type==6 ? fp16(b)*(q-16) : fp16(b)*q+fp16(b+2);
}
}
#undef BHRAMA_QUANT
