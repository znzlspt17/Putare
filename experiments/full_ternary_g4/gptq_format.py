"""GPTQ 체크포인트의 보정 버전과 읽기 호환 형식."""

GPTQ_FORMAT = 'putare_ternary_h64_g64_tied_lookup_v3'
PREVIOUS_GPTQ_FORMAT = 'putare_ternary_h64_g64_tied_first_v2'
SUPPORTED_GPTQ_FORMATS = (GPTQ_FORMAT, PREVIOUS_GPTQ_FORMAT)
