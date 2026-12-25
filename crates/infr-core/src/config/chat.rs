//! Chat prompt rendering settings.

use std::path::PathBuf;

use super::partial::cfg_struct;

cfg_struct! {
    /// Chat prompt rendering knobs (`infr run`, `infr serve`).
    ChatCfg / PartialChatCfg {
        /// `INFR_CHAT_TEMPLATE_FILE`: path to a Jinja2 chat-template file that replaces the
        /// model's embedded `tokenizer.chat_template` (and lets a model without one run).
        /// Unset = use the model's embedded template.
        template_file: Option<PathBuf> = None,
    }
}
