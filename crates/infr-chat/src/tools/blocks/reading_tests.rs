use super::*;

/// Every block of `text` read, none making a call, and the bytes looked through.
fn looked(text: &str) -> usize {
    let mut blocks = CallBlocks::new(text);
    blocks.read(0, |_, _| Body::Text, |_, _| ControlFlow::Continue(()));
    blocks.searched
}

/// Whatever repeats, reading what each block leaves takes time in the text's length.
#[test]
fn reading_past_repeated_blocks_is_linear_in_the_text() {
    const BLOCKS: usize = 1000;
    for block in [
        "<tool_call>",
        "<tool_call>{",
        "<tool_call>{}",
        "<tool_call>{}</tool_call>",
        "<tool_call>{\"</tool_call>",
        "<tool_call><function=f>",
        "<tool_call><function=f></function></tool_call>",
        "<|tool_call>",
        "<|tool_call>call:f{",
        "<|tool_call>call:f{}<tool_call|>",
        "<|tool_call><|\"|>",
        "<|tool_call><tool_call>",
        "<|tool_call>call:",
        "<|tool_call>{",
        "<tool_call><a>",
        "<tool_call>w\n",
        "<tool_call>w</tool_call>",
        "<tool_call>{'</tool_call>",
    ] {
        for tail in ["", "</tool_call>", "<tool_call|>"] {
            let text = block.repeat(BLOCKS) + tail;
            let searched = looked(&text);
            assert!(searched <= 8 * text.len(), "{block}{tail}: {searched}");
        }
    }
}
