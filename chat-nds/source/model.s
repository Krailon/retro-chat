.section .rodata.model,"a"
.balign 4
.global model
.hidden model
model:
.incbin "training/runs/export/model.bin"
#ifndef __arm__
.section .note.GNU-stack,"",@progbits
#endif
