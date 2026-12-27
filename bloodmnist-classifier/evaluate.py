"""A 组员的正式评估入口，默认一次核对并测试全部模型。"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import f1_score
import dataset
from models import build_model

ROOT = Path(__file__).resolve().parent
RUNS = {f'run_{i:03}': f'M{i}' for i in (1, 2, 3)}

@torch.inference_mode()
def infer(model, split, mid):
    loader = dataset.get_loader(split, mid, batch_size=64)
    model.eval()
    ys, scores, loss = [], [], 0.
    for x, y in loader:
        out = model(x)
        loss += torch.nn.functional.cross_entropy(out, y, reduction='sum').item()
        ys.append(y.numpy())
        scores.append(out.softmax(1).numpy())
    y, p = np.concatenate(ys), np.concatenate(scores)
    if not np.array_equal(y, loader.dataset.labels) or p.shape != (len(y), 8):
        raise ValueError('样本或类别顺序异常')
    if not np.isfinite(p).all() or not np.allclose(p.sum(1), 1, atol=1e-6):
        raise ValueError('概率异常')
    return y, p, loss/len(y)

def verify(run):
    folder = ROOT/'runs'/run
    cfg = dataset.read_json(folder/'config.json')
    with (folder/'history.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    best = min(rows, key=lambda r: float(r['val_loss']))
    ck = torch.load(folder/'best.pt', map_location='cpu', weights_only=True)
    mid = cfg['model_id']
    if mid != RUNS[run] or cfg['data_source'] != 'real' or cfg != ck['config']:
        raise ValueError(f'{run} 配置与检查点不符')
    if not (dataset.params == ck['preprocess'] == cfg['preprocess']):
        raise ValueError(f'{run} 预处理不一致')
    if [int(r['epoch']) for r in rows] != list(range(1,cfg['epochs']+1)):
        raise ValueError('日志缺轮或重复')
    if int(best['epoch']) != ck['epoch'] or abs(float(best['val_loss'])-ck['val_loss']) > 1e-6:
        raise ValueError('检查点不对应最低验证损失')
    model = build_model(cfg)
    model.load_state_dict(ck['model_state'], strict=True)
    y, p, loss = infer(model, 'val', mid)
    pred = p.argmax(1)
    val = dict(val_loss=loss, val_acc=float(np.mean(y == pred)),
               val_macro_f1=float(f1_score(y, pred, average='macro')))
    for k, v in val.items():
        if abs(float(best[k])-v) > 1e-5:
            raise ValueError(f'{run} {k} 日志 {best[k]}，复算 {v}')
    stats = dict(run_id=run, model=mid, epoch=ck['epoch'], **val,
                 parameters=sum(w.numel() for w in model.parameters()),
                 seconds=round(sum(float(r['seconds']) for r in rows), 3))
    print('验证通过', stats, flush=True)
    return model, stats

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-id', choices=list(RUNS), help='只复算指定实验')
    parser.add_argument('--val-only', action='store_true', help='仅核对验证集')
    args = parser.parse_args()
    torch.set_num_threads(min(6, torch.get_num_threads()))
    if hashlib.md5(dataset.DATA.read_bytes()).hexdigest() != '2b94928a2ae4916078ca51e05b6b800b':
        raise ValueError('请核对 data/bloodmnist_64.npz 文件版本')
    chosen = [args.run_id] if args.run_id else list(RUNS)
    entries = [verify(run) for run in chosen]
    if not args.run_id:
        winner = max(entries, key=lambda pair: pair[1]['val_macro_f1'])[1]['model']
        print('按验证集 Macro-F1 推荐', winner, flush=True)
    if args.val_only:
        return
    report = ROOT/'report'
    report.mkdir(exist_ok=True)
    for model, info in entries:
        run = info['run_id']
        y, p, _ = infer(model, 'test', info['model'])
        pred = p.argmax(1)
        folder = ROOT/'runs'/run/'eval'
        folder.mkdir(exist_ok=True)
        with (folder/'predictions.csv').open('w', encoding='utf-8', newline='') as f:
            w = csv.writer(f)
            w.writerow(['index','y_true','y_pred']+[f'p{i}' for i in range(8)])
            for i, probs in enumerate(p):
                w.writerow([i, int(y[i]), int(pred[i]), *map(float, probs)])
        (report/f'{run}_validation.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
        print(run, '测试样本', len(y), '判对', int((pred==y).sum()), flush=True)
    from analysis_report import generate
    generate(chosen)

if __name__ == '__main__':
    main()
