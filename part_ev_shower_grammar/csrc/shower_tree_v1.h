#ifndef SHOWER_TREE_V1_H
#define SHOWER_TREE_V1_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
enum { SHOWER_ABI=1, SHOWER_MAX_N=128, SHOWER_MAX_T=255, SHOWER_MAX_E=254, SHOWER_MAX_MODE_E=252 };
typedef struct {
    int32_t round,kind,b,a,c,ub,ua,uo,e1,e2,enew,o1,o2;
} ShowerEvent;
typedef struct {
    uint32_t abi,size;
    int32_t n,used,root,internals,edges,events,mode_edges,unary_versions,final_root_unary;
    int32_t parent[255],child_offsets[256],children[254],depth[255],height[255];
    uint64_t membership[255][2];
    double vectors[255][4];
    float physical[255][16],edge_physical[254][8],node_weights[255],edge_weights[254],energy_weights[128];
    ShowerEvent schedule[126];
    int32_t mode_endpoints[252][2];
    uint64_t distance_calls,heap_pushes,heap_pops,stale_pops,build_nanoseconds,schedule_nanoseconds;
} ShowerTree;
typedef struct {uint32_t abi,size;int32_t code,jet;char message[512];} ShowerStatus;
uint64_t shower_tree_size_v1(void);
int32_t shower_tree_batch_v1(uint32_t abi,uint32_t input_size,int32_t batch,int32_t n,
    const double *vectors,const uint8_t *mask,ShowerTree *output,uint64_t output_bytes,
    int32_t workers,ShowerStatus *status);
/* Validate immutable native output before vectorized packing. No neural arithmetic. */
int32_t shower_tree_validate_batch_v1(uint32_t abi,uint32_t input_size,int32_t batch,
    const ShowerTree *trees,uint64_t tree_bytes,ShowerStatus *status);
#ifdef __cplusplus
}
#endif
#endif
