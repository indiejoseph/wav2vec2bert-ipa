import os
import argparse
from data_collator import Wav2Vec2BertDataCollatorCTCWithPadding
from datasets import load_from_disk
import evaluate
import time
from transformers import (
    Wav2Vec2CTCTokenizer,
    TrainingArguments,
    AddedToken,
    Trainer,
    Wav2Vec2BertForCTC,
    Wav2Vec2BertProcessor,
    SeamlessM4TFeatureExtractor,
)
import numpy as np

wer_metric = evaluate.load("wer")


def train(model_id: str, dataset: str, output_dir: str):
    # load dataset
    ds = load_from_disk(dataset)

    # load tokenizer
    tokenizer = Wav2Vec2CTCTokenizer(
        "vocab.json", unk_token="[UNK]", pad_token="[PAD]", word_delimiter_token="|"
    )
    # fix token splitting problem
    for key in tokenizer.get_vocab().keys():
        if key not in tokenizer.special_tokens_map.values():
            idx = tokenizer.get_vocab()[key]
            tokenizer._added_tokens_decoder[idx] = AddedToken(
                key, lstrip=False, rstrip=False
            )

    # load processor
    feature_extractor = SeamlessM4TFeatureExtractor.from_pretrained(model_id)
    processor = Wav2Vec2BertProcessor(
        feature_extractor=feature_extractor, tokenizer=tokenizer
    )

    def prepare_dataset(batch):
        audio = batch["audio"]
        batch["input_features"] = processor(audio, sampling_rate=16_000).input_features[
            0
        ]
        batch["input_lengths"] = len(batch["input_features"])
        batch["labels"] = processor(text=batch["labels"]).input_ids

        return batch

    ds = ds.map(prepare_dataset, num_proc=1)

    ds = ds.train_test_split(
        test_size=0.01,
        shuffle=True,
        seed=42,
    )

    # ds.save_to_disk("processed_dataset")

    # load model
    model = Wav2Vec2BertForCTC.from_pretrained(
        model_id,
        attention_dropout=0.2,
        hidden_dropout=0.2,
        feat_proj_dropout=0.0,
        mask_time_prob=0.0,
        layerdrop=0.0,
        add_adapter=True,
        ctc_loss_reduction="mean",
        pad_token_id=processor.tokenizer.pad_token_id,
        vocab_size=len(processor.tokenizer),
    )
    model.config.update(
        {
            "vocab_size": len(tokenizer),
        }
    )

    data_collator = Wav2Vec2BertDataCollatorCTCWithPadding(
        processor=processor, padding=True
    )

    def compute_metrics(pred):
        logits = pred.predictions[0]
        pred_ids = np.argmax(logits, axis=-1)

        # replace -100 with padding
        pred.label_ids[pred.label_ids == -100] = processor.tokenizer.pad_token_id

        pred_str = processor.batch_decode(pred_ids)

        # we do not want to group tokens when computing the metrics
        label_str = processor.batch_decode(pred.label_ids, group_tokens=False)

        wer = wer_metric.compute(predictions=pred_str, references=label_str)

        return {"per": wer}

    training_args = TrainingArguments(
        output_dir=output_dir,
        group_by_length=True,
        per_device_train_batch_size=256,
        per_device_eval_batch_size=64,
        gradient_accumulation_steps=1,
        eval_strategy="steps",
        num_train_epochs=10,
        bf16=True,
        gradient_checkpointing=True,
        overwrite_output_dir=True,  # set to False to continue training
        save_steps=1000,
        eval_steps=1000,
        logging_steps=100,
        learning_rate=1e-3,
        weight_decay=0.005,
        warmup_steps=200,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="per",
        greater_is_better=False,
        # report_to="wandb",
        run_name="wav2vec2bert-ipa" + time.strftime("%Y-%m-%d-%H-%M-%S"),
    )

    trainer = Trainer(
        model=model,
        data_collator=data_collator,
        args=training_args,
        compute_metrics=compute_metrics,
        train_dataset=ds["train"],
        eval_dataset=ds["test"],
        processing_class=processor,
    )

    trainer.train()


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("model_id", type=str, default="facebook/w2v-bert-2.0")
    args.add_argument("dataset", type=str, default="dataset")
    args.add_argument("--output_dir", type=str, default="checkpoints")
    args = args.parse_args()

    train(args.model_id, args.dataset, args.output_dir)
