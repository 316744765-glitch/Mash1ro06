"""Visual language for the BloodMNIST lab notebook-style web UI."""

from __future__ import annotations

CSS = """
:root {
  --ink: #12313a;
  --ink-soft: #36555e;
  --muted: #6a7f86;
  --line: #d8e3df;
  --line-strong: #bdcec9;
  --surface: #ffffff;
  --surface-soft: #f4f8f6;
  --canvas: #f3f6f3;
  --teal: #0c665d;
  --teal-deep: #084b45;
  --teal-soft: #dcefe9;
  --amber: #a7660d;
  --amber-soft: #fff4d8;
  --red: #a33a32;
  --red-soft: #fdecea;
  --radius: 16px;
}

html, body, .stApp, button, input, textarea, select {
  font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans SC", sans-serif;
}

/* Never let the text-font override replace Streamlit's Material icon font. */
[data-testid="stIconMaterial"] {
  font-family: "Material Symbols Rounded", "Material Symbols Outlined", sans-serif;
  font-weight: normal;
  font-style: normal;
  line-height: 1;
  letter-spacing: normal;
  text-transform: none;
  white-space: nowrap;
  direction: ltr;
  font-feature-settings: "liga";
  -webkit-font-feature-settings: "liga";
  -webkit-font-smoothing: antialiased;
}

.stApp {
  color: var(--ink);
  background:
    radial-gradient(circle at 93% 2%, rgba(14, 113, 101, .09), transparent 24rem),
    radial-gradient(circle at 6% 98%, rgba(193, 141, 52, .055), transparent 24rem),
    var(--canvas);
}

[data-testid="stHeader"] {
  background: transparent;
}

/* Keep the sidebar's expand button reachable after a user collapses the sidebar.
   Hide only the cloud/deploy/menu widgets, not the whole toolbar. */
[data-testid="stToolbarActions"],
[data-testid="stAppDeployButton"],
[data-testid="stMainMenu"] {
  display: none !important;
}

[data-testid="stMain"] .block-container {
  max-width: 1400px;
  padding-top: 1.8rem;
  padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
  background:
    linear-gradient(180deg, rgba(255,255,255,.56), rgba(230,241,236,.55)),
    #eaf1ee;
  border-right: 1px solid #d6e2dc;
}

[data-testid="stSidebar"] > div:first-child {
  padding-top: 1.15rem;
}

[data-testid="stSidebar"] .stRadio > div {
  gap: .3rem;
}

[data-testid="stSidebar"] .stRadio label {
  padding: .62rem .78rem;
  border-radius: 11px;
  border: 1px solid transparent;
  transition: background .15s ease, border-color .15s ease;
}

[data-testid="stSidebar"] .stRadio label:hover {
  background: rgba(255, 255, 255, .65);
}

[data-testid="stSidebar"] .stRadio label:has(input:checked) {
  background: #fff;
  border-color: #c5d9d2;
  box-shadow: 0 5px 16px rgba(28, 69, 62, .06);
}

[data-testid="stSidebar"] .stRadio label p {
  font-size: .96rem;
  font-weight: 650;
  color: #1c3e3f;
  letter-spacing: .005em;
}

[data-testid="stSidebar"] .stRadio [data-testid="stMarkdownContainer"] p {
  padding-left: 0;
}

.bm-brand {
  margin: 0 0 1.2rem 0;
  padding: 0 .15rem;
}

.bm-brand .bm-mark {
  width: 38px;
  height: 38px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  border-radius: 12px;
  background: #124f4a;
  color: #f6fffb;
  font-size: 1rem;
  font-weight: 800;
  letter-spacing: -.04em;
  vertical-align: middle;
}

.bm-brand .bm-word {
  display: inline-block;
  vertical-align: middle;
  margin-left: .68rem;
  line-height: 1.14;
}

.bm-brand .bm-word b {
  display: block;
  font-family: Georgia, "Times New Roman", serif;
  font-size: 1.24rem;
  letter-spacing: .035em;
  color: #113c3b;
  font-weight: 700;
}

.bm-brand .bm-word span {
  display: block;
  margin-top: .2rem;
  font-size: .69rem;
  letter-spacing: .065em;
  color: #64807e;
  font-weight: 600;
}

.side-label {
  color: #78908c;
  font-size: .68rem;
  letter-spacing: .16em;
  font-weight: 700;
  text-transform: uppercase;
  margin: 1.05rem .1rem .42rem .1rem;
}

.side-hint {
  color: #56706f;
  font-size: .81rem;
  line-height: 1.62;
  margin: .38rem .1rem;
}

.side-rule {
  height: 1px;
  background: #cfded9;
  margin: .9rem 0 .8rem 0;
}

.side-footer {
  color: #78908c;
  font-size: .72rem;
  line-height: 1.6;
  margin-top: 1.15rem;
}

.mode-pill, .state-chip, .soft-tag {
  display: inline-flex;
  align-items: center;
  gap: .34rem;
  border-radius: 999px;
  padding: .22rem .6rem;
  font-size: .74rem;
  font-weight: 700;
  white-space: nowrap;
  vertical-align: middle;
}

.mode-pill.mock {
  background: #fff2c9;
  color: #76500c;
  border: 1px solid #ead08b;
}

.mode-pill.real {
  background: #d9f1ea;
  color: #0c5c54;
  border: 1px solid #a9d8cb;
}

.soft-tag {
  background: #edf5f2;
  color: #3d6963;
  border: 1px solid #d4e4de;
  font-weight: 600;
}

.soft-tag.amber {
  background: #fff6df;
  color: #8b5a0a;
  border-color: #eedcaf;
}

.state-chip.blue { background: #e6f2f8; color: #1d617e; border: 1px solid #bbdcea; }
.state-chip.green { background: #ddf1e8; color: #17614e; border: 1px solid #afdac9; }
.state-chip.amber { background: #fff2d4; color: #8b5a0a; border: 1px solid #ecd7a4; }
.state-chip.red { background: #fce8e5; color: #963a31; border: 1px solid #f0c2bc; }
.state-chip.neutral { background: #edf2f0; color: #506a68; border: 1px solid #cfddda; }

.eyebrow {
  display: flex;
  align-items: center;
  gap: .55rem;
  margin: .15rem 0 .55rem 0;
  color: #537973;
  font-size: .72rem;
  font-weight: 700;
  letter-spacing: .16em;
  text-transform: uppercase;
}

.eyebrow::before {
  content: "";
  width: 1.7rem;
  height: 2px;
  border-radius: 2px;
  background: #20867a;
}

.page-title {
  margin: 0 0 .5rem 0;
  color: #0d3039;
  font-family: Georgia, "Noto Serif SC", "Songti SC", "Microsoft YaHei", serif;
  font-size: clamp(2.05rem, 4vw, 3.2rem);
  line-height: 1.12;
  letter-spacing: -.022em;
  font-weight: 700;
}

.lede {
  margin: 0 0 1.0rem 0;
  max-width: 880px;
  color: #577078;
  font-size: 1.0rem;
  line-height: 1.78;
}

.top-rule {
  width: 100%;
  height: 1px;
  background: linear-gradient(90deg, #bdd2cc, rgba(189,210,204,.15));
  margin: .3rem 0 1rem 0;
}

.mock-banner, .real-banner {
  display: flex;
  gap: .8rem;
  align-items: flex-start;
  margin: .7rem 0 1.2rem 0;
  padding: .82rem 1rem;
  border-radius: 12px;
  line-height: 1.62;
  font-size: .86rem;
}

.mock-banner {
  background: #fff8e5;
  border: 1px solid #eed899;
  color: #654b12;
  border-left: 3px solid #d4982e;
}

.real-banner {
  background: #eaf6f1;
  border: 1px solid #bcdccf;
  color: #22574d;
  border-left: 3px solid #2f9181;
}

.mock-banner .tag, .real-banner .tag {
  flex: 0 0 auto;
  font-size: .67rem;
  letter-spacing: .1em;
  font-weight: 800;
  padding: .16rem .48rem;
  border-radius: 6px;
  margin-top: .12rem;
}

.mock-banner .tag { background: #e5ab3f; color: #422e06; }
.real-banner .tag { background: #1a766b; color: #f6fffc; }

.section-heading {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: .8rem;
  margin: .3rem 0 .8rem 0;
}

.section-heading .kicker {
  display: block;
  color: #639188;
  font-size: .67rem;
  font-weight: 700;
  letter-spacing: .15em;
  text-transform: uppercase;
  margin-bottom: .22rem;
}

.section-heading h3, .card-title {
  margin: 0;
  color: #123b40;
  font-weight: 700;
  font-size: 1.28rem;
  letter-spacing: -.01em;
}

.section-heading .aside {
  color: #78908e;
  font-size: .78rem;
  white-space: nowrap;
}

.stButton > button {
  border-radius: 10px;
  border-color: #c6d7d2;
  min-height: 2.45rem;
  font-weight: 650;
  color: #214948;
  background: #fff;
  transition: transform .1s ease, box-shadow .12s ease, background .12s ease;
}

.stButton > button:hover:not(:disabled) {
  border-color: #7eb3a8;
  color: #0d5f56;
  box-shadow: 0 4px 12px rgba(17, 89, 79, .08);
  transform: translateY(-1px);
}

.stButton > button[kind="primary"] {
  color: #f8fffc;
  background: #0d5e57;
  border-color: #0d5e57;
  box-shadow: 0 4px 12px rgba(13, 94, 87, .16);
}

.stButton > button[kind="primary"]:hover:not(:disabled) {
  color: #fff;
  background: #0b4e49;
  border-color: #0b4e49;
}

.stButton > button:disabled {
  color: #9ab0ac;
  background: #eef3f1;
  border-color: #d9e4e0;
  opacity: .9;
}

[data-testid="stVerticalBlockBorderWrapper"] {
  border: 1px solid #d5e1dc !important;
  border-radius: 16px !important;
  background: rgba(255,255,255,.87);
  box-shadow: 0 8px 26px rgba(30, 67, 62, .035);
}

[data-testid="stMetric"] {
  border: 1px solid #d7e3de;
  border-radius: 12px;
  background: #fff;
  padding: .75rem .85rem;
  min-height: 95px;
}

[data-testid="stMetricLabel"] p {
  color: #6a807e !important;
  font-size: .77rem !important;
  font-weight: 600 !important;
}

[data-testid="stMetricValue"] {
  color: #123b40;
  font-family: Georgia, "Times New Roman", serif;
  font-size: 1.65rem !important;
}

[data-testid="stProgress"] > div > div > div > div {
  background: linear-gradient(90deg, #0e6d62, #58b49d);
}

.state-panel-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: .6rem;
  flex-wrap: wrap;
  margin: 0 0 .15rem 0;
}

.run-title {
  margin: 0;
  font-family: Georgia, "Times New Roman", serif;
  font-size: 1.55rem;
  color: #12373c;
  font-weight: 700;
  letter-spacing: -.01em;
}

.run-subtitle {
  color: #6b8181;
  font-size: .8rem;
  margin: .25rem 0 .75rem 0;
  line-height: 1.55;
}

.status-message {
  border-left: 2px solid #9abdb5;
  padding: .2rem 0 .2rem .66rem;
  color: #4d6866;
  font-size: .85rem;
  line-height: 1.6;
  margin: .35rem 0 .8rem 0;
}

.mini-stats {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: .55rem;
  margin: .6rem 0 .8rem 0;
}

.mini-stat {
  border: 1px solid #dae6e1;
  border-radius: 10px;
  padding: .58rem .65rem;
  background: #fbfdfc;
}

.mini-stat .label {
  color: #7b918e;
  font-size: .68rem;
  font-weight: 600;
  margin-bottom: .18rem;
}

.mini-stat .value {
  color: #173e40;
  font-family: Georgia, "Times New Roman", serif;
  font-size: 1.14rem;
  font-weight: 700;
  line-height: 1.25;
}

.empty-state {
  border: 1px dashed #b8cfc8;
  border-radius: 14px;
  background: rgba(244, 249, 247, .72);
  padding: 1.5rem 1.25rem;
  text-align: left;
}

.empty-state .empty-symbol {
  width: 38px;
  height: 38px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  border-radius: 12px;
  background: #e5f2ed;
  color: #2f7d70;
  font-weight: 800;
  font-size: 1rem;
  margin-bottom: .6rem;
}

.empty-state h4 {
  color: #254a4c;
  font-size: 1.03rem;
  margin: .1rem 0 .3rem 0;
}

.empty-state p {
  color: #69817e;
  font-size: .84rem;
  line-height: 1.7;
  margin: 0;
  max-width: 650px;
}

.result-headline {
  display: flex;
  align-items: baseline;
  flex-wrap: wrap;
  gap: .55rem;
  margin: .5rem 0 .65rem 0;
}

.result-headline .verdict-label {
  color: #5e7773;
  font-size: .8rem;
  font-weight: 600;
}

.result-headline .verdict-class {
  color: #0c4c47;
  font-family: Georgia, "Noto Serif SC", "Songti SC", serif;
  font-weight: 700;
  font-size: 2.05rem;
  line-height: 1.1;
}

.result-headline .verdict-id {
  color: #78908d;
  font-size: .82rem;
}

.review-alert {
  display: flex;
  gap: .65rem;
  align-items: flex-start;
  padding: .72rem .82rem;
  border-radius: 10px;
  background: #fff3d8;
  border: 1px solid #ecd59f;
  color: #78500a;
  font-size: .84rem;
  line-height: 1.65;
}

.review-alert.pass {
  background: #e8f5ef;
  border-color: #bfdfd2;
  color: #246050;
}

.review-alert .mark {
  font-weight: 800;
  border-radius: 50%;
  width: 1.28rem;
  height: 1.28rem;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex: 0 0 auto;
  margin-top: .06rem;
  font-size: .73rem;
  background: rgba(166, 106, 18, .14);
}

.review-alert.pass .mark {
  background: rgba(36, 96, 80, .12);
}

.source-row {
  display: flex;
  gap: .4rem;
  flex-wrap: wrap;
  align-items: center;
  margin: .35rem 0 .6rem 0;
}

.file-chip {
  font-family: Consolas, "Courier New", monospace;
  font-size: .74rem;
  padding: .18rem .48rem;
  border-radius: 6px;
  background: #edf4f1;
  border: 1px solid #d9e5e0;
  color: #3f6963;
}

.mini-probs {
  margin-top: .42rem;
}

.mini-prob-row {
  display: grid;
  grid-template-columns: 96px 1fr 50px;
  align-items: center;
  gap: .35rem;
  margin: .23rem 0;
  font-size: .68rem;
  color: #59706e;
}

.mini-prob-row.is-pred {
  color: #0c5d54;
  font-weight: 700;
}

.mini-prob-label {
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.mini-prob-track {
  height: 5px;
  background: #edf2f0;
  border-radius: 99px;
  overflow: hidden;
}

.mini-prob-fill {
  height: 100%;
  background: #aacbc3;
  border-radius: 99px;
}

.mini-prob-row.is-pred .mini-prob-fill {
  background: #1c8a7c;
}

.mini-prob-num {
  text-align: right;
  font-variant-numeric: tabular-nums;
}

.exhibit-quote {
  margin: .05rem 0 .35rem 0;
  color: #1b4848;
  font-size: .85rem;
  line-height: 1.55;
}

.budget-note {
  color: #6a807d;
  font-size: .8rem;
  line-height: 1.7;
}

.stCaptionContainer p {
  color: #74908c !important;
}

.streamlit-expanderHeader {
  color: #375e5a;
  font-weight: 600;
}

.stTabs [data-baseweb="tab-list"] {
  gap: .2rem;
  border-bottom: 1px solid #d8e4df;
}

.stTabs [data-baseweb="tab"] {
  color: #607a76;
  border-radius: 8px 8px 0 0;
  padding-left: .75rem;
  padding-right: .75rem;
}

.stTabs [aria-selected="true"] {
  color: #0c5d54 !important;
  font-weight: 700;
}

details summary p {
  font-weight: 600;
  color: #395e59;
}

/* Keep the generous whitespace in the main canvas, not inside tight cards. */
[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stVerticalBlockBorderWrapper"] {
  box-shadow: none;
  background: #ffffff;
}

@media (max-width: 900px) {
  [data-testid="stMain"] .block-container { padding-top: 1.2rem; }
  .page-title { font-size: 2rem; }
  .mini-stats { grid-template-columns: 1fr; }
}
"""
