# Project Direction
 
| | |
|---|---|
| **Course** | Machine Learning and Data Mining II, USTH |
| **Lecturer** | Dr. Doan Nhat Quang |
| **Team** | 6 members |
| **Last updated** | 24 December 2026 |
 
This document records the current direction of the project. It contains only the decisions in force. When a decision changes, the old text is replaced, not kept.
 
## 1. Topic and objectives
 
- **Topic:** recognition of hand-drawn circuit symbols (11 classes). Approved by the lecturer on 9 December 2026.
- **Main objective:** correct use of the clustering and classification methods taught in the course. The course accepts either one. In this project, classification is the main part and clustering is an optional extra.
- **Secondary objective:** methods from outside the course (for example image processing) are considered only after all core steps are complete.
 
## 2. Deliverables
 
| Deliverable | Requirements |
|---|---|
| Report | English, LaTeX (Overleaf), at least 6 pages, no source code |
| Slides | English |
| Presentation | 10 minutes + 5 minutes Q&A, all members present |
| Demo | Optional |
 
The report and the presentation cover: introduction, motivation and contribution; project process (how the models were built); data analysis with statistics; experiments (protocol, complexity or running time); evaluation and discussion (quality criteria, comparison of models, perspectives).
 
## 3. Data
 
### 3.1 Source
 
- The dataset was drawn by the six team members (P1–P6) and one outside person (P7) on a web page for hand-drawn input: 11 symbols, 5 device pairs.
- The split is by person (Section 3.2).
 
### 3.2 Split
 
| Set | Contributors | Drawings | Use |
|---|---|---|---|
| Development | P1–P5 | 1,636 (after this project's cleaning) | Tuning with leave-one-person-out cross-validation (5 folds) |
| Final test | P6–P7 | 658 (count before this project's cleaning) | One final evaluation, run once after all settings are fixed |
 
### 3.3 Cleaning
 
Cleaning is implemented in this project's own code.
 
**Automatic steps**
- Repeated points: only exact copies are removed.
- Tiny marks: threshold of 10 px, applied to whole drawings only. No threshold is applied to single strokes, because switch dots are often strokes of length 0.
- A removal list of 16 drawings, checked visually (wrong label, stray stroke, extra ink, unfinished), is applied by drawing id.
 
**Landmark steps**
 
All distances are fractions of the drawing size, which is the diagonal of the ink box.
 
| Step | Rule | Threshold |
|---|---|---|
| Normalize | Each drawing is scaled so that its size is 1 | — |
| Snap | Lines closer than this distance count as touching. Landmarks closer than this distance count as one | 4% |
| Smooth | Before corners are searched, each point is averaged with its neighbours up to this distance | 2% |
| Corner | A change of direction larger than this angle is a corner | 55° |
| Dot | A curled stroke smaller than this size, or a tap, is a switch dot. Landmarks inside a dot are ignored | 12% |
 
- Overshoot shorter than the snap distance is already ignored, so there is no separate trimming step.
- A corner closer to an endpoint than the snap distance is ignored, because it is usually a small hook of the pen.
- The thresholds were chosen on P1–P5 by comparing the detected landmarks with the ideal number of landmarks of each symbol.
 
### 3.4 Data privacy
 
- The drawings are private. Contributors are identified by person codes (P1–P7) only.
- The drawings are never committed to the repository. A `.gitignore` rule blocks the data folder.
 
## 4. Features
 
The input to all models is a set of 11 features designed from the strokes of the cleaned JSON drawings: landmark features (endpoints, junctions, corners, dots) and simple stroke features. This approach follows a suggestion by the lecturer. The feature list was chosen on P1–P5 only.
 
| Feature | Meaning |
|---|---|
| `n_strokes` | Number of strokes |
| `ink_length` | Total length of all strokes ÷ drawing size |
| `width_share` | Width ÷ (width + height) |
| `straightness` | Sum of the start-to-end distances of the strokes ÷ total length |
| `longest_stroke_share` | Length of the longest stroke ÷ total length |
| `height_ratio` | Height of the second-tallest stroke ÷ height of the tallest stroke |
| `n_endpoints` | Number of endpoints: places that only one line leaves |
| `n_junctions` | Number of junctions: places that three or more lines leave |
| `n_corners` | Number of corners: places where a line changes direction sharply |
| `n_dots` | Number of switch dots |
| `junction_share` | Junctions ÷ (junctions + endpoints) |
 
## 5. Experimental protocol
 
- Standardization, PCA and feature selection are fitted inside each training fold only.
- Clustering uses P1–P5 without labels. Labels are used only to score the clusters.
- All thresholds and settings are chosen on P1–P5 only.
- The final test on P6–P7 is run once, after all settings are fixed.
 
## 6. Methods
 
All methods below come from the course slides.
 
| Task | Methods | Evaluation |
|---|---|---|
| Statistics and dimension reduction | PCA | — |
| Feature selection | Variance filter; random forest importance | — |
| Classification | kNN; random forest, with the decision tree explained as its building block | Accuracy, confusion matrix |
| Clustering (optional) | k-means; AHC with complete linkage | Davies-Bouldin index, Accuracy, NMI |
 
**Excluded methods**
- SVM: left out because of limited time.
- DBSCAN: the parameters ε and minPts are hard to tune and to defend.
- Perceptron: binary classification only.
 
**Fallback if time runs short:** clustering is left out. kNN and random forest are kept in all cases.
 
## 7. Work plan
 
| Step | Content |
|---|---|
| 1 | Landmark features |
| 2 | Data analysis |
| 3 | Statistics and PCA |
| 4 | Feature selection |
| 5 | Clustering (optional) |
| 6 | Classification, final test and error analysis |
| 7 | Methods from outside the course, only after step 6 is complete |
 
Steps 1 and 2 can run in parallel. Steps 3, 4 and 6 follow in order. Step 5 can run in parallel once the features are ready, and no other step waits for it.
 
**Main risk:** limited time for the core steps, which overlap with other course deadlines in the same weeks.
 
## 8. Code repository
 
- Repository: `mldm2-circuit-symbols` on GitHub. It is public so that the `main` branch can be protected on GitHub Free.
- The drawings are never committed (see Section 3.4).
 
## 9. Open decisions
 
The following points are not yet decided. They must not be assumed in code, report or slides.
 
- Whether to remove further outliers. The team lead decides before any model results are produced.
- Which method from outside the course to use in step 7, if any.
- The report template or format, and the submission method (to be confirmed with the lecturer).
