#ifndef PROJECTL6_XMA2_DECODER_H
#define PROJECTL6_XMA2_DECODER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PROJECTL6_XMA2_PACKET_BYTES 2048u

typedef struct ProjectL6Xma2Decoder ProjectL6Xma2Decoder;
typedef struct ProjectL6Xma2PcmBlock ProjectL6Xma2PcmBlock;

enum ProjectL6Xma2Status {
  PROJECTL6_XMA2_OK = 0,
  PROJECTL6_XMA2_INVALID_ARGUMENT = 1,
  PROJECTL6_XMA2_INVALID_FORMAT = 2,
  PROJECTL6_XMA2_BAD_PACKET_SIZE = 3,
  PROJECTL6_XMA2_OUT_OF_MEMORY = 4,
  PROJECTL6_XMA2_DECODER_FAILURE = 5,
  PROJECTL6_XMA2_PANIC = 6,
};

int32_t pl6_xma2_decoder_create(uint32_t sample_rate, uint32_t channels,
                                    ProjectL6Xma2Decoder **out_decoder);
int32_t pl6_xma2_decode_buffer(ProjectL6Xma2Decoder *decoder,
                                   const uint8_t *input, size_t input_len,
                                   ProjectL6Xma2PcmBlock **out_block);
void pl6_xma2_decoder_destroy(ProjectL6Xma2Decoder *decoder);
const int16_t *pl6_xma2_pcm_data(const ProjectL6Xma2PcmBlock *block);
size_t pl6_xma2_pcm_sample_count(const ProjectL6Xma2PcmBlock *block);
void pl6_xma2_pcm_destroy(ProjectL6Xma2PcmBlock *block);

#ifdef __cplusplus
}
#endif

#endif
