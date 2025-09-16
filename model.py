from dataclasses import dataclass
from transformers import (
    Wav2Vec2BertModel,
    Wav2Vec2BertPreTrainedModel,
    Wav2Vec2BertProcessor,
)
from transformers.models.wav2vec2_bert.modeling_wav2vec2_bert import (
    _HIDDEN_STATES_START_POSITION,
)
from transformers.modeling_outputs import ModelOutput
import torch
import torch.nn as nn
import logging
from typing import Optional, Tuple, Union

logger = logging.getLogger(__name__)


@dataclass
class Wave2Vec2BertForIPAOutput(ModelOutput):
    """
    Output type of Wav2Vec2BertForCantonese
    """

    loss: Optional[torch.FloatTensor] = None
    phone_logits: torch.FloatTensor = None
    lid_logits: torch.FloatTensor = None
    phone_loss: Optional[torch.FloatTensor] = None
    lid_loss: Optional[torch.FloatTensor] = None
    hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    attentions: Optional[Tuple[torch.FloatTensor]] = None


class Wav2Vec2BertForIPA(Wav2Vec2BertPreTrainedModel):
    """
    Wav2Vec2BertForIPA is a Wav2Vec2BertModel with a language model head on top (a linear layer on top of the hidden-states output) that outputs phone and language id logits.
    """

    def __init__(
        self,
        config,
    ):
        super().__init__(config)

        self.wav2vec2_bert = Wav2Vec2BertModel(config)
        self.dropout = nn.Dropout(config.final_dropout)
        self.n_lid = config.n_lid

        if config.vocab_size is None:
            raise ValueError(
                f"You are trying to instantiate {self.__class__} with a configuration that "
                "does not define the vocabulary size of the language model head. Please "
                "instantiate the model as follows: `Wav2Vec2BertForCTC.from_pretrained(..., vocab_size=vocab_size)`. "
                "or define `vocab_size` of your model's configuration."
            )
        output_hidden_size = (
            config.output_hidden_size
            if hasattr(config, "add_adapter") and config.add_adapter
            else config.hidden_size
        )
        self.phone_head = nn.Linear(output_hidden_size, config.vocab_size)
        self.lid_head = nn.Linear(output_hidden_size, config.n_lid)

        # Initialize weights and apply final processing
        self.post_init()

    def forward(
        self,
        input_features: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        phone_labels: Optional[torch.Tensor] = None,
        lid_labels: Optional[torch.Tensor] = None,
    ) -> Union[Tuple, Wave2Vec2BertForIPAOutput]:
        if phone_labels is not None and phone_labels.max() >= self.config.vocab_size:
            raise ValueError(
                f"Label values must be <= vocab_size: {self.config.vocab_size}"
            )

        if lid_labels is not None and lid_labels.max() >= self.n_lid:
            raise ValueError(f"Label values must be <= n_lid: {self.n_lid}")

        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        outputs = self.wav2vec2_bert(
            input_features,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        hidden_states = outputs[0]
        hidden_states = self.dropout(hidden_states)

        phone_logits = self.phone_head(hidden_states)
        lid_logits = self.lid_head(hidden_states)

        loss = None
        phone_loss = None
        lid_loss = None

        if phone_labels is not None and lid_labels is not None:
            # retrieve loss input_lengths from attention_mask
            attention_mask = (
                attention_mask
                if attention_mask is not None
                else torch.ones(
                    input_features.shape[:2],
                    device=input_features.device,
                    dtype=torch.long,
                )
            )
            input_lengths = self._get_feat_extract_output_lengths(
                attention_mask.sum([-1])
            ).to(torch.long)

            # assuming that padded tokens are filled with -100
            # when not being attended to
            phone_labels_mask = phone_labels >= 0
            phone_target_lengths = phone_labels_mask.sum(-1)
            phone_flattened_targets = phone_labels.masked_select(phone_labels_mask)

            # ctc_loss doesn't support fp16
            phone_log_probs = nn.functional.log_softmax(
                phone_logits, dim=-1, dtype=torch.float32
            ).transpose(0, 1)

            with torch.backends.cudnn.flags(enabled=False):
                phone_loss = nn.functional.ctc_loss(
                    phone_log_probs,
                    phone_flattened_targets,
                    input_lengths,
                    phone_target_lengths,
                    blank=self.config.pad_token_id,
                    reduction=self.config.ctc_loss_reduction,
                    zero_infinity=self.config.ctc_zero_infinity,
                )

            lid_labels_mask = lid_labels >= 0
            lid_target_lengths = lid_labels_mask.sum(-1)
            lid_flattened_targets = lid_labels.masked_select(lid_labels_mask)

            lid_log_probs = nn.functional.log_softmax(
                lid_logits, dim=-1, dtype=torch.float32
            ).transpose(0, 1)

            with torch.backends.cudnn.flags(enabled=False):
                lid_loss = nn.functional.ctc_loss(
                    lid_log_probs,
                    lid_flattened_targets,
                    input_lengths,
                    lid_target_lengths,
                    blank=self.config.pad_token_id,
                    reduction=self.config.ctc_loss_reduction,
                    zero_infinity=self.config.ctc_zero_infinity,
                )

            loss = phone_loss + lid_loss

        if not return_dict:
            output = (phone_logits, lid_logits) + outputs[
                _HIDDEN_STATES_START_POSITION:
            ]
            return ((loss,) + output) if loss is not None else output

        return Wave2Vec2BertForIPAOutput(
            loss=loss,
            phone_logits=phone_logits,
            lid_logits=lid_logits,
            phone_loss=phone_loss,
            lid_loss=lid_loss,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def inference(
        self,
        processor: Wav2Vec2BertProcessor,
        input_features: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ):
        outputs = self.forward(
            input_features=input_features,
            attention_mask=attention_mask,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
        )
        phone_logits = outputs.phone_logits
        lid_logits = outputs.lid_logits
        phone_pred_ids = torch.argmax(phone_logits, dim=-1)
        lid_pred_ids = torch.argmax(lid_logits, dim=-1)
        phone_pred = processor.batch_decode(phone_pred_ids)[0]

        return {"lid": lid_pred_ids, "phone": phone_pred}
