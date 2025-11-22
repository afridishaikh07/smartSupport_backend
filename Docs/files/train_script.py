
"""
train_script.py
Standalone script to fine-tune DistilBERT on the CSV dataset.
Usage:
    python train_script.py --data_path /path/intent_dataset_english_hinglish.csv --output_dir ./saved_model
"""
import argparse
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
import evaluate
import numpy as np

def main(args):
    ds = load_dataset('csv', data_files={'train': args.data_path})['train'].train_test_split(test_size=0.12, seed=42)
    label_list = sorted(list(set(ds['train']['label'])))
    label2id = {l:i for i,l in enumerate(label_list)}
    ds = ds.map(lambda x: {'labels': [label2id[l] for l in x['label']]}, batched=True)
    tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')
    ds = ds.map(lambda x: tokenizer(x['text'], truncation=True, padding='max_length', max_length=128), batched=True)
    ds.set_format(type='torch', columns=['input_ids','attention_mask','labels'])

    model = AutoModelForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=len(label_list))

    metric = evaluate.load('accuracy')
    def compute_metrics(pred):
        labels = pred.label_ids
        preds = np.argmax(pred.predictions, axis=1)
        acc = metric.compute(predictions=preds, references=labels)
        return {'accuracy': acc['accuracy']}

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        evaluation_strategy='epoch',
        save_strategy='epoch',
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        num_train_epochs=3,
        weight_decay=0.01,
        learning_rate=3e-5,
        load_best_model_at_end=True,
        metric_for_best_model='accuracy'
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds['train'],
        eval_dataset=ds['test'],
        tokenizer=tokenizer,
        compute_metrics=compute_metrics
    )

    trainer.train()
    trainer.evaluate()
    trainer.save_model(args.output_dir)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./saved_model')
    args = parser.parse_args()
    main(args)
