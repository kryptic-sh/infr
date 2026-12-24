# `dot_accelerated` ignores the feature bit

2026-12-07.

On a pre-1.3 driver that lists `VK_KHR_shader_integer_dot_product` and reports
`integerDotProduct4x8BitPackedSignedAccelerated` but leaves
`shaderIntegerDotProduct` false, `DeviceFacts.dot_accelerated` stays true while
`caps.i8_dot` is false. That turns `gemv.kq_fma` (default `!dot_accelerated`)
off and affects `slow_class`, so decode would take the slow float GEMV with
neither path. Low priority: no device here reaches it, and
`shaderIntegerDotProduct` should be required from 1.3 (recalled, not verified
against the spec). `listing_facts` queries no features, so a fix means either a
features query there or deriving `dot_accelerated` from the probed feature bit;
the owner's call.
