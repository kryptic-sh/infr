// The two-code activations' second step (quant_q8.comp's `-DLO`): the second int8 code of an
// element counts in units of dact / QUANT_Q8_LO_DIV. MIRRORS `QUANT_Q8_LO_DIV` in recorder.rs
// (`quant_q8_lo_div_matches_shader`).
#define QUANT_Q8_LO_DIV 254.0
