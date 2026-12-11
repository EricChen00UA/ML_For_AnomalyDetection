# 工業瑕疵檢測專案說明：執行流程、方法原理與程式架構

> 對象：EricChen 與組員。請搭配程式資料夾 `mvtec_anomaly_project/` 一起看。
>
> 測試狀態：整套程式（step 1 到 step 5，兩種特徵）已經在一個「模擬的 metal_nut 小資料集」上完整跑過，
> 單元測試全部通過。因為我的環境連不到 Hugging Face，也下載不了 ResNet-18 的預訓練權重，
> 所以這份文件沒有真實的實驗數字，真實結果要在你們的電腦上跑出來。

---

## 目錄

1. 一張圖看懂整個專案
2. 專案在解決什麼問題
3. 執行流程：每一步做什麼
4. 資料怎麼切：為什麼要有 validation 和合成瑕疵
5. 方法原理（在哪一步、怎麼算、程式在哪）
   - 5.1 Feature extraction 特徵擷取
   - 5.2 合成瑕疵 CutPaste
   - 5.3 PCA
   - 5.4 k-means
   - 5.5 k-NN 與記憶庫 (memory bank)
   - 5.6 後處理與評估指標
   - 5.7 GA 與 NSGA-II（記憶庫壓縮）
   - 5.8 One-Class SVM 與 GMM（報告後新增的兩個正常模型）
6. 程式架構怎麼設計、為什麼這樣設計
7. 每個檔案在做什麼
8. 在 VS Code 上開始
9. 輸出怎麼看、報告要放什麼
10. 常見問題（也是教授可能會問的）
11. 下一步與注意事項

---

## 1. 一張圖看懂整個專案

```
              ┌──────────────── 只用「正常」照片學習 ────────────────┐
 train/good ──► 特徵擷取 ──► PCA / k-means / k-NN 學「正常長什麼樣子」
               (ResNet-18 或 手工特徵)              │
                                                    ▼
 validation 正常圖 + 合成瑕疵 (CutPaste) ──► 調參數、定門檻 (step 3)
                                                    │
                                                    ▼
 test（真的瑕疵，只用一次） ──────────────► 最終成績 + 熱圖 (step 4)
                                                    │
                                                    ▼
 k-NN 記憶庫太大 ──► GA / NSGA-II 壓縮記憶庫 (step 5，主要貢獻)
```

一句話：**只看過正常的螺帽，就要能指出哪一顆有瑕疵、瑕疵在哪裡；再研究怎麼用最少的記憶體做到。**

---

## 2. 專案在解決什麼問題

**為什麼不用一般的分類 (classification)？**
產線上的瑕疵品很少，種類又多（刮痕、變形、顏色異常…），很難收集到「每一種瑕疵都有很多張」的資料，
而且明天可能出現從沒見過的新瑕疵。所以改用 **異常偵測 (anomaly detection)**：
只用正常品學「正常長什麼樣子」，跟正常差太多的就判定為瑕疵。這叫 **unsupervised**（訓練時沒有瑕疵標籤）。

**要回答兩件事**

| 層級 | 問題 | 輸出 |
|---|---|---|
| image-level | 這張照片有沒有瑕疵？ | 每張圖一個異常分數 (anomaly score) |
| pixel-level | 瑕疵在哪裡？ | 每個像素一個分數，畫成熱圖 (heatmap) |

**資料：MVTec AD 的 metal_nut（Hugging Face 鏡像）**

- `train/good`：220 張正常圖（700×700 彩色）。
- `test`：good 22、bent 25、color 22、flip 23、scratch 23，共 115 張（數量以 step 1 印出的為準）。
- `ground_truth`：每張瑕疵圖都有一張黑白 mask，白色 = 瑕疵像素，用來算 pixel-level 成績。

**三個研究問題 (Research Questions)**

| RQ | 問題 | 對應步驟 |
|---|---|---|
| RQ1 | PCA、k-means、k-NN 三種「正常模型」哪個最好？代價（記憶體、速度）是多少？ | step 3、4 |
| RQ2 | 特徵有多重要？CNN 特徵 vs 手工特徵 (HOG / LBP / 顏色) | step 2 到 4 跑兩次 |
| RQ3 | k-NN 的記憶庫可以用 GA / NSGA-II 壓縮到多小、還保持多少準確度？比隨機挑、greedy coreset、k-means 中心好嗎？ | step 5（主要貢獻） |

---

## 3. 執行流程：每一步做什麼

| Step | 指令 | 做什麼 | 用到的方法 | 碰 test 嗎 | 主要輸出 |
|---|---|---|---|---|---|
| 0 | `python scripts/download_data.py` | 下載 metal_nut | 無 | 無 | `data/mvtec/metal_nut/` |
| 1 | `python scripts/step1_check_data.py` | 檢查張數與 mask，畫範例圖和合成瑕疵 | CutPaste（只畫圖） | 只數張數、畫範例 | `results/metal_nut/data/*.png` |
| 2 | `python scripts/step2_extract_features.py` | 切 train / validation、做合成瑕疵、把所有照片轉成 patch 特徵並存檔 | Feature extraction、CutPaste、標準化 | 只算特徵存起來，不看結果 | `cache/metal_nut_resnet18.npz` |
| 3 | `python scripts/step3_tune_on_val.py` | 模型用 train 建立，在 validation 比較參數，選最好的 | PCA、k-means、k-NN、greedy coreset、AUROC | 不碰 | `tuning.csv`、`best_params.json` |
| 4 | `python scripts/step4_final_test.py` | 用選好的參數在 test 上評估「一次」 | 上面全部 + 門檻、recall / FPR / F1 | 用（唯一一次） | `test/test_results.csv`、熱圖、ROC |
| 5 | `python scripts/step5_memory_compression.py` | 記憶庫壓縮實驗 | k-NN、GA、NSGA-II、三種 baseline | 只報告最後成績 | `compression/*.csv`、取捨曲線圖 |

**完整的執行順序**

```bash
python scripts/download_data.py
python scripts/step1_check_data.py
# RQ1：CNN 特徵
python scripts/step2_extract_features.py
python scripts/step3_tune_on_val.py
python scripts/step4_final_test.py
# RQ2：ViT-B/16 特徵（同樣三步，加上 --extractor vit_b16；第一次會下載約 330 MB 權重）
python scripts/step2_extract_features.py --extractor vit_b16
python scripts/step3_tune_on_val.py --extractor vit_b16
python scripts/step4_final_test.py --extractor vit_b16
# RQ2：手工特徵（同樣三步，加上 --extractor handcrafted）
python scripts/step2_extract_features.py --extractor handcrafted
python scripts/step3_tune_on_val.py --extractor handcrafted
python scripts/step4_final_test.py --extractor handcrafted
# RQ3：記憶庫壓縮（預設用 CNN 特徵）
python scripts/step5_memory_compression.py
```

想先確認程式能跑，step 3 到 5 可以加 `--config configs/quick.yaml`（搜尋範圍小很多）。

**已經調過參數的特徵，只想加新模型**（例如 ResNet-18 加 One-Class SVM 和 GMM）：
step 3 只調新模型就好，舊模型在 `tuning.csv` 和 `best_params.json` 裡的結果會保留；
step 4 要跑全部模型（不加 `--models`），因為 `test_results.csv` 只會寫這次跑的模型。

```bash
python scripts/step3_tune_on_val.py --models ocsvm gmm
python scripts/step4_final_test.py
```

**大概要跑多久**（我用真實大小的假資料在 4 核心 CPU 上量的，筆電差不多）：
step 2 約 1 分鐘（第一次會另外下載約 45 MB 的 ResNet 權重）、step 3 約 2 分鐘、step 4 約 1 分鐘、
step 5 約 5 到 10 分鐘（quick 版約 1 到 2 分鐘）。

---

## 4. 資料怎麼切：為什麼要有 validation 和合成瑕疵

```
train/good 220 張 ──(seed 42 隨機)──► train 176 張：唯一用來「學正常」的資料
                                  └─► validation 44 張正常圖 ──► 每張做 1 張合成瑕疵 = 44 張
test 115 張（真瑕疵 + 正常） ─────────► 只在 step 4 / 5 最後評估
```

| 資料 | 用途 | 為什麼 |
|---|---|---|
| train（176 張正常） | 建立 PCA / k-means / k-NN | 模型只能看正常品 |
| validation 正常（44 張） | 調參數、定警報門檻 | 模型沒看過的正常圖，才能測出「誤報」 |
| 合成瑕疵（44 張） | 調參數、step 5 的 fitness | 調參需要有瑕疵可以比較，但真瑕疵要留給 test |
| test（115 張） | 最終成績，只用一次 | 用 test 調參等於偷看考卷，分數會太樂觀、不可信 |

注意：合成瑕疵不等於真瑕疵，所以 validation 分數只是「調參用的參考」，最終以 test 為準。
兩者的差距本身就是報告可以討論的點。

---

## 5. 方法原理

先記住一個核心觀念：**patch（小區塊）**。
224×224 的照片被切成 28×28 = 784 個 patch，每個 patch 對應原圖 8×8 像素的位置，
每個 patch 會變成一個「特徵向量」（一串數字）。之後所有模型都是在比較這些向量，不是直接比像素。
train 有 176 張 × 784 = 137,984 個正常 patch 向量，這就是模型學習的材料。

### 5.1 Feature extraction 特徵擷取（Step 2）

**為什麼需要？** 直接比像素很脆弱：光線稍微不同、零件稍微位移，像素值就大變。
我們需要的是「描述局部長相（紋理、形狀、邊緣）」的數字，這就是特徵 (feature)。

#### (A) CNN 特徵：凍結的 ResNet-18（主要方法）

**原理**：CNN 由很多層卷積 (convolution) 組成，每層用一組小濾鏡在影像上滑動，算「這個位置像不像某種圖樣」。
淺層學到邊緣、顏色；中層學到紋理、局部形狀；深層學到「這是貓還是車」這種類別資訊。
ResNet-18 已經在 ImageNet（約 120 萬張、1000 類）上訓練好，所以它中間層的濾鏡是很通用的紋理 / 形狀偵測器。

**我們怎麼用**（`src/features/cnn.py`）：

```
224×224×3 照片
  1. 用 ImageNet 的平均 / 標準差做標準化
  2. 往前算 (forward)：conv1 → layer1 → layer2 (28×28×128) → layer3 (14×14×256)，layer4 不算
  3. 每張特徵圖做 3×3 平均：每個 patch 也包含鄰居資訊，對微小位移比較穩定
  4. layer3 用 bilinear 放大成 28×28，和 layer2 接起來 → 28×28×384
```

**「凍結」的意思**：不訓練、不微調、不給它看任何瑕疵。它只是一個「把照片換成數字」的固定工具。
真正「學正常、判斷異常」的是我們自己寫的 PCA / k-means / k-NN。

**為什麼選 layer2 + layer3**：layer1 太低階（只有細小邊緣），layer4 太偏向 ImageNet 類別而且只有 7×7；
中間層剛好描述局部紋理和形狀，解析度也夠（PatchCore 論文也是這樣選）。

#### (B) 手工特徵：HOG-style + LBP + 顏色（RQ2 的 baseline）

不用神經網路，直接用公式算每個 8×8 小格子 (cell) 的 25 個數字（`src/features/handcrafted.py`）：

| 特徵 | 數量 | 怎麼算 | 抓得到什麼 |
|---|---|---|---|
| HOG-style 梯度直方圖 | 9 | Sobel 算每個像素的梯度大小與方向 (0 到 180°)，方向分 9 格，把梯度大小累加到對應的格子 | 邊緣朝哪個方向、有多強：刮痕、變形 |
| uniform LBP 直方圖 | 10 | 每個像素和圓周上 8 個鄰居比亮度，比較大記 1、比較小記 0，得到一個 8 位元的碼；uniform 版本歸成 10 種（平坦、邊、角…），統計每種的出現比例 | 表面紋理 |
| 顏色統計 | 6 | R、G、B 的平均與標準差 | 顏色異常、污漬 |

再接上「周圍 3×3 格子的平均」→ 每個 patch 50 維。最後用 **train 的平均與標準差做 z-score 標準化**，
因為各特徵的單位差很多，不標準化的話，距離會被數值大的特徵主導。

#### (C) Transformer 特徵：凍結的 ViT-B/16（報告後新增的第二個 pretrained 模型）

**原理**：Vision Transformer 不用卷積，而是把照片切成 14×14 個 16×16 像素的小方塊，每塊變成一個 768 維的
token，再經過 12 個 Transformer block。每個 block 裡的 self-attention 讓每個 token 都能參考「整張圖」的所有 token。
跟 ResNet-18 一樣，用 ImageNet 訓練好的權重、完全凍結。

**我們怎麼用**（`src/features/vit.py`）：

```
224×224×3 照片
  1. 用 ImageNet 的平均 / 標準差做標準化（跟 ResNet 一樣）
  2. 切成 14×14 個 16×16 小方塊 → 每塊一個 768 維 token，加上 class token 和位置編碼 (position embedding)
  3. 往前算到第 9 個 block 就停（第 10 到 12 個不算）
  4. 取第 6 和第 9 個 block 的輸出，丟掉 class token，各自過「下一個 block 的 LayerNorm」
  5. 各自做 3×3 平均，接起來 → 14×14×1536
```

**為什麼選第 6 和第 9 個 block**：跟 ResNet 選 layer2 / layer3 同樣的相對深度（網路的一半和四分之三）；
最後幾個 block 偏向 ImageNet 分類。**為什麼過 LayerNorm**：網路自己從來不直接用 token 的原始數值，
每個 block 一開始都先做 LayerNorm，所以我們拿「下一個 block 看到的樣子」。

**跟 ResNet-18 比，差在哪**（報告可以討論的點）：

| | ResNet-18 | ViT-B/16 |
|---|---|---|
| 網格 | 28×28，每格 8×8 像素 | 14×14，每格 16×16 像素（比較粗，細刮痕可能更難定位） |
| 每格看到的範圍 | 局部，越深層看越大（receptive field） | 每一層都能看整張圖（self-attention） |
| 每個 patch 的維度 | 384 | 1536 |

**驗證**：`tests/test_core.py` 確認我們自己拆開的 forward 和 torchvision 原本的 forward 結果完全一樣。

**特徵存檔**：step 2 把所有特徵存成 `cache/metal_nut_<extractor>.npz`（float16 省一半空間），
step 3 到 5 直接讀，不用每次重跑 CNN。

### 5.2 合成瑕疵 CutPaste（Step 2 產生；Step 1 先畫出來看）

**原理**（Li et al., CVPR 2021）：從同一張正常圖剪下一小塊，改變亮度 / 顏色，
（細長的「疤痕 scar」再隨機旋轉），貼到物體上另一個位置。
結果是照片局部出現「不連續、不該在那裡的東西」，跟真實瑕疵（刮痕、異物、缺角）的局部特性很像，
而且我們知道貼在哪裡，所以有 mask。

**步驟**（`src/synthetic.py` 的 `cutpaste()`）：

1. 隨機決定形狀（各 50%）：矩形（面積佔全圖 2% 到 10%、長寬比 0.3 到 3.3）或疤痕（長 10% 到 25%、寬 2 到 6 像素）
2. Cut：從隨機位置剪下這一塊
3. 改外觀：亮度乘上 0.8 到 1.2、再加上 ±20% 的偏移
4. 疤痕旋轉 -60° 到 60°
5. Paste：貼到中央 70% 的範圍（物體所在）內的隨機位置；如果貼上去跟原本幾乎一樣（平均差不到 8 個灰階），重抽
6. 輸出新照片 + mask

**跟原論文的差別（報告要講清楚）**：原論文用 CutPaste 來「訓練」一個分類器；
我們只用它做 validation 的假瑕疵（調參、定 step 5 的 fitness），**不拿來訓練模型**。
參數在 `configs/default.yaml` 的 `synthetic:` 區塊。

### 5.3 PCA 主成分分析（Step 3 擬合與調參，Step 4 測試）

**直覺**：384 維的正常 patch 其實集中在一個比較低維的「子空間」裡（很多維度彼此相關）。
PCA 找出變化最大的幾個方向（主成分），用它們就能描述大部分的正常變化。
瑕疵 patch 含有正常資料沒有的成分，投影到正常子空間再還原時會「還原不回來」，殘差就是異常分數。

**運算**（`src/models/pca_model.py`，用 `np.linalg.eigh` 自己做特徵分解，沒有直接用 sklearn PCA）：

```
1. 平均：           μ = mean(X)                         X：正常 patch，n × 384
2. 共變異數矩陣：   C = (X − μ)ᵀ (X − μ) / (n − 1)        384 × 384
3. 特徵分解：       C = V Λ Vᵀ   λ（特徵值）= 該方向的變異量，由大到小排序
4. 選 K：           累積解釋變異比例 ≥ 0.95 的最小 K（0.80 / 0.90 / 0.95 / 0.99 在 step 3 比較）
5. W = 前 K 個特徵向量（384 × K）
6. 打分數：         z = Wᵀ(x − μ)       （在正常子空間的座標）
                    x̂ = μ + W z         （還原）
                    score = ‖x − x̂‖     （還原誤差 reconstruction error）
```

**參數的影響**：解釋比例太小 → 連正常的變化也還原不好（誤報多）；
太大 → 子空間大到連瑕疵也能還原（漏報多）。所以要用 validation 選。

**優缺點**：模型很小（只存 μ 和 W）、很快；但它假設正常資料是「一個線性子空間」，
正常樣子很多種的時候（例如物體邊緣、平面、背景差很多）會比較吃虧。

### 5.4 k-means 分群（Step 3 / 4；也是 Step 5 的候選池）

**直覺**：把十幾萬個正常 patch 分成 K 群，每群的中心 (centroid) = 一種「典型的正常樣子」
（例如：螺帽邊緣、平坦金屬面、孔洞內側、背景）。新 patch 離最近的中心越遠，就越不像任何一種正常樣子。

**演算法（Lloyd's algorithm）**：

```
1. 初始化 K 個中心（k-means++：盡量挑彼此距離遠的點當起點）
2. 指派 (assignment)：每個 patch 歸到最近的中心
3. 更新 (update)：每個中心移到它那一群的平均
4. 重複 2、3，直到中心幾乎不動
   （目標：最小化每個點到自己中心的距離平方和，稱為 inertia）
打分數：score(x) = min_j ‖x − c_j‖     （到最近中心的距離）
```

**參數**：K = 10 / 25 / 50 / 100 / 200 在 step 3 比較。K 太小，每個中心要代表太多種樣子，
正常 patch 也會離中心很遠（誤報）；K 越大越接近 k-NN，但模型越大。

**實作**：擬合用 `sklearn.cluster.KMeans`（課程允許的內建函式），打分數的距離計算是自己寫的
（`src/models/kmeans_model.py`、`src/memory.py`）。為了速度，PCA 與 k-means 只用 5 萬個隨機挑的正常 patch 擬合。

### 5.5 k-NN 與記憶庫 memory bank（Step 3 / 4；Step 5 的主角）

**直覺**：最直接的作法：把正常 patch 記下來（記憶庫 memory bank），
新 patch 去找「最像的 k 個正常 patch」，距離就是異常分數。
正常 patch 一定找得到很像的鄰居；瑕疵 patch 找不到，距離就大。

```
score(x) = 最近 k 個記憶向量的距離平均       （k = 1 時就是最近的距離）
距離計算：‖a − b‖² = ‖a‖² + ‖b‖² − 2 a·b      → 一次矩陣乘法算一整塊（src/distances.py）
```

**問題**：全部存的話是 137,984 × 384 個數字，約 212 MB，而且每個 test patch 都要和十幾萬個比，很慢。

**解法：只存一部分**（`memory_ratio = 0.10`，約 13,800 個）。怎麼挑？（`src/memory.py`）

| 挑法 | 做法 | 特性 |
|---|---|---|
| random | 隨機挑 | 稀有但正常的樣子可能沒被挑到，造成誤報 |
| greedy coreset（k-center greedy，PatchCore 用的） | 先隨機挑一個；之後每次都挑「離目前已選的點最遠」的那一個 | 少量的點就能覆蓋整個正常分佈，包括稀有樣子 |

greedy 為了加速，先用隨機投影把 384 維降到 128 維再算距離
（Johnson–Lindenstrauss 定理：隨機投影大致保持點和點之間的距離）。

**參數**：k = 1 / 3 / 5 在 step 3 比較；`memory_ratio` 和 `memory_sampler` 在設定檔。

**預期**：k-NN 通常是三者最好的（它不假設正常資料長什麼形狀），代價是記憶體與速度，
這正是 step 5 要解決的問題。

### 5.6 後處理與評估指標（Step 3 / 4 / 5 共用）

**後處理**（`src/postprocess.py`）：

```
28×28 patch 分數 → bilinear 放大成 224×224 → Gaussian 平滑 (σ = 4) → 熱圖
整張圖的分數 = 熱圖最大值（只要有一處很不正常，整張就算有瑕疵）
```

Gaussian 平滑可以去掉單一 patch 的雜訊，讓熱圖連續、比較符合瑕疵的形狀。

**評估指標**（`src/metrics.py`、`src/evaluation.py`）：

| 指標 | 意思 | 用途 |
|---|---|---|
| image AUROC | 隨機拿一張瑕疵圖和一張正常圖，瑕疵圖分數比較高的機率（1 = 完美、0.5 = 亂猜）；不用選門檻 | 比較模型「有沒有瑕疵」的判斷力 |
| pixel AUROC | 同樣的概念，但對象是每一個像素 vs ground-truth mask | 比較「瑕疵在哪裡」的定位能力 |
| 門檻 threshold | validation 正常圖分數的第 95 百分位：預期約 5% 的正常品會誤報；只用正常圖就能決定 | 實際產線需要一個「要不要警報」的線 |
| recall | 瑕疵品被抓到的比例 | 漏檢多不多 |
| FPR | 正常品被誤報的比例 | 誤報多不多 |
| precision、F1 | 警報中真的是瑕疵的比例；recall 與 precision 的調和平均 | 綜合表現 |
| per-defect | 每種瑕疵（bent / color / flip / scratch）分開算 | 找出哪一種最難 |
| ms / image、memory MB | 每張圖的時間（特徵擷取 + 打分數）、模型存了多少數字 | RQ1、RQ3 的代價 |

step 3 選參數的標準：validation 的 **mean AUROC = (image AUROC + pixel AUROC) / 2**。

### 5.7 GA 與 NSGA-II：記憶庫壓縮（Step 5，主要貢獻，RQ3）

**問題**：能不能只存幾百個向量（而不是一萬多個），偵測表現還差不多？

**設定**（`scripts/step5_memory_compression.py`、`src/optimize/`）：

1. **候選池**：先用 k-means 把正常 patch 濃縮成 1000 個候選向量。
2. **一個解（個體 individual）**：長度 1000 的 0 / 1 字串，1 = 這個候選向量放進記憶庫。
3. **fitness 只用 validation**（正常 + 合成瑕疵）：mean(image AUROC, patch AUROC)。
4. **加速技巧**：先算好「每個候選 → 每個 validation patch」的距離矩陣（1000 × 68,992），
   之後任何一個子集合的 k-NN 分數，只要對被選中的那幾列取最小值，每次評估大約 10 到 30 毫秒
   （`src/optimize/fitness.py`）。

**GA（單目標，`src/optimize/ga.py`）**：fitness = AUROC − λ × 保留比例（λ = 0.2）

```
初始族群：40 個隨機個體（每個保留 2% 到 50% 的候選）
每一代：
  tournament selection：隨機抽 3 個，最好的當父母
  uniform crossover：小孩的每個位元隨機來自爸爸或媽媽
  bit-flip mutation：每個位元以 1/1000 的機率翻轉
  elitism：最好的 2 個直接留到下一代
重複 60 代，取最好的個體
```

**NSGA-II（多目標，`src/optimize/nsga2.py`）**：同時最小化「1 − AUROC」和「保留比例」，不把它們合成一個分數。

| 元件 | 意思 |
|---|---|
| dominate 支配 | A 兩個目標都不比 B 差、且至少一個更好，就說 A 支配 B |
| non-dominated sorting | 沒被任何人支配的解 = 第 1 層（Pareto front）；拿掉它們後再找第 2 層，以此類推 |
| crowding distance | 同一層裡，離鄰居越遠的解越優先保留，讓 front 均勻展開、保持多樣性 |
| 選擇 | 父母和小孩一起競爭（elitism），先比層級、同層再比 crowding distance |
| hypervolume | front 在目標空間「蓋住」的面積，越大越好，用來看有沒有收斂 |

**結果**：一整條「記憶庫大小 vs 準確度」的取捨曲線，實際使用時可以依硬體限制挑一個點。

**比較對象 (baselines)**：同樣大小（50 / 100 / 200 / 400 / 800）的 random、greedy coreset、k-means 中心，
以及 step 3 / 4 的大記憶庫（reference）。step 5 的 k-NN 一律用 k = 1，讓比較公平。

**可以討論的點**：GA 可能「過度配合」validation（合成瑕疵），在 test 上不一定一樣好；
把 validation 和 test 的分數並排，這本身就是有價值的發現。

### 5.8 One-Class SVM 與 GMM（報告後新增的兩個正常模型）

教授要我們多比一兩個模型。一般的 SVM、XGBoost 需要「正常」和「瑕疵」兩種標籤（監督式學習），
我們的設定是只有正常資料，所以選它們的「只看正常資料」版本。

**One-Class SVM**（`src/models/ocsvm_model.py`）

直覺：在特徵空間畫一條「包住大部分正常 patch」的邊界。用 RBF kernel，所以邊界可以彎曲、分成好幾塊。
邊界只由少數正常 patch（支持向量 support vectors）決定。

```
k(x, s) = exp(−γ‖x − s‖²)                     兩個 patch 越像，越接近 1
score(x) = ρ − Σ αᵢ k(x, sᵢ)                   在邊界外 → 分數 > 0；越遠分數越高
γ = gamma_scale / (D × 特徵變異數)              gamma_scale = 1 就是 sklearn 的預設 "scale"
```

| 參數 | 意思 | 怎麼決定 |
|---|---|---|
| `gamma_scale` | kernel 寬度。小 → 邊界很平滑、包住整團資料（像平均，跟 k-means 一樣可能把夾在正常 patch 中間的瑕疵也包進去）；大 → 邊界緊貼訓練 patch（越來越像 k-NN，但支持向量更多、更慢） | step 3 在 1 / 3 / 10 / 30 / 100 / 300 中選 |
| `nu` | 最多幾 % 的訓練 patch 可以在邊界外 | 固定 0.1（我們用假資料測過，影響很小） |
| `max_samples` | 只用 1 萬個隨機 patch 擬合 | 訓練時間大約跟 patch 數的平方成正比 |

為什麼調 γ 不調 nu：用假資料試的時候，γ 從小到大，patch AUROC 從 0.26 變到 0.98；nu 改變不到 0.02。
擬合用 sklearn（libsvm），打分數是我們自己的程式，單元測試確認和 sklearn 的 `decision_function` 一樣。
缺點：離所有支持向量都很遠時，kernel 都接近 0，分數會「飽和」在 ρ，很不一樣的瑕疵可能拿到差不多的分數。

**GMM 高斯混合模型**（`src/models/gmm_model.py`）

直覺：跟 k-means 很像，也是 K 群，但每一群除了中心還有「形狀」（共變異矩陣 Σ）。
沿著正常 patch 本來就會變化的方向離開中心，懲罰很小；往正常 patch 從不變化的方向離開，懲罰很大。
這就是 Mahalanobis 距離。

```
p(x) = Σₖ πₖ N(x | μₖ, Σₖ)                    K 個高斯分佈的加權和
score(x) = −log p(x)                            機率越低，越不正常
K = 1 時：score(x) = ½ (x − μ)ᵀ Σ⁻¹ (x − μ) + 常數   （Mahalanobis 距離平方的一半）
```

| 參數 | 意思 | 怎麼決定 |
|---|---|---|
| `n_components` (K) | 幾個高斯分佈；K = 1 就是單一高斯 | step 3 在 1 / 2 / 4 / 8 中選 |
| `reg_covar` | 每個 Σ 的對角線加上「平均特徵變異數 × 0.01」，讓幾百維的 Σ 一定可以求反矩陣 | 固定 |
| `max_samples` | 用 2 萬個隨機 patch 擬合 | 速度 |

跟我們的診斷實驗的關係：k-means 在 colour 上比較差，是因為它的距離混進了「正常 patch 也有的變化」(inside)。
Mahalanobis 距離會把 inside 方向的距離縮小、outside 方向的放大，所以**預期 GMM 能改善 k-means 在 colour 上的弱點**。
這是要用實驗驗證的假設，不是已知結果。

擬合用 sklearn（EM 演算法），打分數是我們自己的程式（用每群反共變異矩陣的 Cholesky 分解），
單元測試確認和 sklearn 的 `score_samples` 一樣。

---

## 6. 程式架構怎麼設計、為什麼這樣設計

```
mvtec_anomaly_project/
├── CLAUDE.md              ← 給 Claude Code 看的專案說明與規則
├── README.md              ← 英文執行說明（報告要求的 run instructions）
├── requirements.txt       ← 需要安裝的套件
├── pytest.ini             ← 單元測試設定
├── configs/
│   ├── default.yaml       ← 正式實驗的所有參數
│   └── quick.yaml         ← 快速檢查用（繼承 default，只把搜尋範圍改小）
├── scripts/               ← 每一步一支可執行的程式（step 0 到 5）
├── src/                   ← 可重複使用的程式庫（被 scripts、tests、notebooks 呼叫）
│   ├── features/          ← 特徵擷取：cnn.py、handcrafted.py
│   ├── models/            ← 正常模型：base.py、pca_model.py、kmeans_model.py、knn_model.py
│   ├── optimize/          ← 記憶庫壓縮：fitness.py、ga.py、nsga2.py
│   └── config / data / synthetic / cache / memory / distances / postprocess / metrics / evaluation / visualize / utils
├── tests/test_core.py     ← 核心演算法的單元測試
├── docs/GUIDE_zh.md       ← 這份說明
├── data/  cache/  results/   ← 資料、特徵快取、結果（都不進 git）
├── notebooks/             ← 自由探索用
└── report/figures/        ← 要放進報告的圖
```

**資料在程式裡的流動（含 shape）**

```
原圖 700×700 → resize 256 → 中央裁切 224 → (224, 224, 3) uint8         src/data.py
→ 特徵 (28, 28, D)：resnet18 D = 384；handcrafted D = 50                  src/features/
→ 存成 cache/<category>_<extractor>.npz (float16)                         src/cache.py
→ 攤平成 patch 向量 (張數 × 784, D) → model.fit(正常 patch)               src/models/
→ model.score_maps → (張數, 28, 28) → 放大 224 + Gaussian → 熱圖           src/postprocess.py
→ 整張分數 = 熱圖最大值 → AUROC、門檻指標                                  src/metrics.py
```

**設計原則與理由**

| 設計 | 為什麼 |
|---|---|
| `scripts/` 和 `src/` 分開 | scripts 是「流程」，每一步可以單獨跑、單獨除錯；src 是「工具」，可以被測試和 notebook 重複使用 |
| 一步一支程式，中間結果存檔 | 改了 step 3 不用重跑 step 2；兩個人可以分工做不同步驟 |
| 參數全部放在 `configs/*.yaml` | 改參數不用改程式；報告的參數表直接從設定檔來；quick / default 兩種模式 |
| 特徵快取 | CNN 特徵擷取是最慢、而且不會變的部分，只做一次；之後調參幾十次都很快 |
| 三個模型共用 `PatchModel` 介面（`fit` / `score_patches` / `memory_mb`） | 評估程式只寫一次，三個模型被完全同樣的方式比較，才公平；以後加新模型只要寫一個 class |
| validation / test 嚴格分離 | step 3 只讀 validation；test 只在 step 4 / 5 出現，避免不小心偷看考卷 |
| 固定亂數種子 (seed 42)、結果存 csv / json | 可重現：組員或教授重跑會得到一樣的結果 |
| 筆電 CPU 就能跑 | 凍結 CNN、float16 快取、分塊計算距離、用子集合擬合 |
| 核心演算法自己寫，基礎工具用函式庫 | 自己寫：PCA 特徵分解、k-NN 距離與記憶庫、greedy coreset、CutPaste、GA、NSGA-II、快速 AUROC；用函式庫：KMeans 擬合、ResNet 權重、LBP 編碼、ROC 曲線。符合 guide「可以用內建函式、不能抄網路上的實作」 |

---

## 7. 每個檔案在做什麼

### scripts/（每一步的入口）

| 檔案 | 做什麼 | 哪一步 |
|---|---|---|
| `download_data.py` | 從 Hugging Face 下載 metal_nut 到 `data/mvtec/` | 0 |
| `step1_check_data.py` | 印出每個資料夾的張數、檢查 mask；畫資料範例與合成瑕疵範例 | 1 |
| `step2_extract_features.py` | 切 train / val → 做合成瑕疵 → 擷取所有特徵 → （手工特徵）標準化 → 存快取 | 2 |
| `step3_tune_on_val.py` | 三個模型 × 各自的參數格點，在 validation 上評估，選最好的存成 `best_params.json` | 3 |
| `step4_final_test.py` | 讀 `best_params.json` → 建模型 → validation 正常圖定門檻 → test 評估一次 → 表格與圖；彙整兩種特徵的結果 | 4 |
| `step5_memory_compression.py` | reference、三種 baseline、候選池、GA、NSGA-II → 全部在 test 上報告 → 表格與圖 | 5 |

### src/（程式庫）

| 檔案 | 做什麼 | 重點函式 / 類別 |
|---|---|---|
| `config.py` | 讀 YAML（支援 `base:` 繼承）、命令列覆寫、固定 seed、決定輸出資料夾 | `load_config`、`config_from_args`、`results_dir` |
| `data.py` | 讀 MVTec 資料夾結構、切 train / val、讀照片與 mask（resize + 裁切，兩者對齊） | `load_split`、`load_image`、`load_mask` |
| `synthetic.py` | CutPaste 合成瑕疵 | `cutpaste`、`make_synthetic_set` |
| `features/cnn.py` | 凍結的 ResNet-18 → 28×28×384 patch 特徵 | `ResNetPatchExtractor` |
| `features/vit.py` | 凍結的 ViT-B/16 → 14×14×1536 patch 特徵 | `ViTPatchExtractor` |
| `features/handcrafted.py` | HOG-style + LBP + 顏色 → 28×28×50 | `HandcraftedExtractor` |
| `features/__init__.py` | 依設定檔選擇特徵擷取器 | `build_extractor` |
| `cache.py` | 特徵快取的存檔 / 讀檔；設定不一致時警告 | `FeatureSet`、`save_features`、`load_features` |
| `distances.py` | 分塊計算歐氏距離、k 近鄰距離 | `knn_distance`、`distance_matrix` |
| `memory.py` | 記憶庫挑選：random、greedy coreset、k-means 中心 | `build_memory`、`greedy_coreset_indices` |
| `models/base.py` | 所有模型共用的介面 | `PatchModel` |
| `models/pca_model.py` | PCA 正常子空間、還原誤差 | `PCAModel` |
| `models/kmeans_model.py` | k-means 正常原型、到最近中心的距離 | `KMeansModel` |
| `models/knn_model.py` | k-NN 記憶庫、到最近 k 個鄰居的距離 | `KNNModel` |
| `models/ocsvm_model.py` | One-Class SVM 邊界（RBF kernel） | `OneClassSVMModel` |
| `models/gmm_model.py` | 高斯混合模型、負對數機率 | `GMMModel` |
| `models/__init__.py` | 建立 / 擬合模型的統一入口 | `build_model`、`fit_model`、`model_params` |
| `postprocess.py` | 放大、平滑、整張分數、patch 被 mask 覆蓋的比例 | `upsample_maps`、`image_scores` |
| `metrics.py` | AUROC、門檻指標、各瑕疵類型指標 | `image_auroc`、`pixel_auroc`、`fast_auroc` |
| `evaluation.py` | step 3 到 5 共用的打分數與評估流程 | `score_images`、`auroc_metrics`、`alarm_threshold` |
| `optimize/fitness.py` | validation fitness、預先算好的距離矩陣 | `ValidationObjective`、`SubsetEvaluator` |
| `optimize/ga.py` | 二元 GA | `run_ga` |
| `optimize/nsga2.py` | NSGA-II、hypervolume | `run_nsga2`、`non_dominated_sort`、`crowding_distance` |
| `visualize.py` | 所有圖：範例、熱圖、ROC、分數分佈、調參曲線、取捨圖、Pareto front | `show_heatmaps`、`plot_memory_tradeoff` 等 |
| `utils.py` | 計時、存 json / csv、印表格、隨機子集合 | `Timer`、`save_table` |

### 其他

| 檔案 | 做什麼 |
|---|---|
| `configs/default.yaml` | 所有參數（每一行都有中英註解） |
| `configs/quick.yaml` | 小搜尋範圍，確認能跑用 |
| `tests/test_core.py` | 9 個單元測試：AUROC、距離、PCA、k-means / k-NN、greedy coreset、NSGA-II 排序與 hypervolume、CutPaste、fitness |
| `CLAUDE.md` | 給 Claude Code 的專案背景、規定、慣例、進度 |
| `README.md` | 英文的安裝與執行說明 |

---

## 8. 在 VS Code 上開始

1. 解壓縮 `mvtec_anomaly_project.zip`，VS Code → File → Open Folder → 選 `mvtec_anomaly_project`。
2. 安裝 Python 3.10 以上的版本，以及 VS Code 的 **Python** 擴充套件（Microsoft）。
3. 開終端機（Terminal → New Terminal），建立虛擬環境並安裝套件：

   ```bash
   python -m venv .venv
   # Windows (PowerShell)： .venv\Scripts\Activate.ps1
   # macOS：                source .venv/bin/activate
   pip install -r requirements.txt
   ```

   Windows 若出現「無法執行指令碼」，先執行 `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`。
4. 右下角（或 Ctrl/Cmd + Shift + P → Python: Select Interpreter）選 `.venv` 的 Python。
5. 先跑單元測試確認環境：`python -m pytest -q`（應該看到 9 passed）。
6. 依第 3 節的順序跑 step 0 到 5。
7. 用 Git 協作：在 GitHub 建一個 private repo，`git init` 後 push；`.gitignore` 已經排除資料、快取和結果。
8. 在 VS Code 裡開 Claude Code，它會自動讀 `CLAUDE.md`，知道專案背景和規定。

GPU 不是必要的；有 NVIDIA GPU 或 Apple M 系列晶片時，step 2 會自動使用。

---

## 9. 輸出怎麼看、報告要放什麼

| 檔案 | 內容 | 報告用途 |
|---|---|---|
| `results/metal_nut/data/dataset_examples.png` | 正常圖與各種瑕疵（紅框 = mask） | 資料介紹 |
| `results/metal_nut/data/synthetic_examples.png` | validation 正常圖與合成瑕疵 | 方法：validation 設計 |
| `<extractor>/tuning.csv`、`tuning.png` | 每個參數在 validation 上的 AUROC | 參數選擇（guide 要求） |
| `<extractor>/val_heatmaps_<model>.png` | 合成瑕疵的熱圖 | 確認模型有抓到假瑕疵 |
| `<extractor>/test/test_results.csv` | 三個模型的 test 成績、門檻、速度、記憶體 | RQ1 主表 |
| `<extractor>/test/per_defect.csv` | 各瑕疵類型的 AUROC 與 recall | 討論哪種瑕疵最難 |
| `<extractor>/test/heatmaps_<model>.png` | 圖、mask、熱圖（白線 = 超過警報門檻的區域） | 定性結果 |
| `<extractor>/test/roc_curves.png`、`score_hist.png` | ROC 曲線、正常 vs 瑕疵的分數分佈 | RQ1 |
| `results/metal_nut/summary_test.csv` | 兩種特徵 × 三個模型 | RQ2 主表 |
| `resnet18/compression/memory_tradeoff.png` | test AUROC vs 記憶庫大小（所有方法） | RQ3 主圖 |
| `resnet18/compression/pareto_val.png` | validation 上的 Pareto front 與 baselines | RQ3 |
| `resnet18/compression/ga_history.png`、`hypervolume.png` | 收斂情形 | RQ3、參數討論 |
| `resnet18/compression/compression.csv` | 每個記憶庫的大小、validation 與 test 成績 | RQ3 主表 |

---

## 10. 常見問題（也是教授可能會問的）

**Q1. 用預訓練的 CNN，算不算用別人的模型直接解題？**
不算。ResNet-18 只是凍結的特徵擷取器：沒有訓練、沒有微調、沒看過任何瑕疵，作用只是把照片轉成數字
（就像 HOG 是一個固定的公式）。判斷正常 / 異常的 PCA、k-means、k-NN、門檻、記憶庫壓縮都是我們自己寫的。
而且 RQ2 會直接比較「換成手工特徵」差多少。

**Q2. 為什麼要合成瑕疵？直接用 test 調參不行嗎？**
用 test 調參等於偷看考卷，最後的分數會過度樂觀。但只用正常圖又沒辦法知道「哪個參數抓瑕疵比較準」，
所以用 CutPaste 從 validation 正常圖做出「位置已知的假瑕疵」來調參，真瑕疵留到最後只用一次。

**Q3. k-NN 一定最好的話，為什麼還要做 PCA 和 k-means？**
RQ1 就是要用數據回答「好多少、代價多少」。PCA 和 k-means 模型小、速度快；
而且 k-means 是 step 5 候選池的來源，PCA / k-means / k-NN 也剛好對應課程的三個主題。

**Q4. 為什麼 GA 不直接從十幾萬個 patch 裡挑？**
搜尋空間太大（每個 patch 選或不選），GA 幾乎不可能收斂。先用 k-means 濃縮成 1000 個候選，
GA / NSGA-II 只決定「哪些候選重要」，而且可以預先算好距離矩陣，每次評估只要幾十毫秒。

**Q5. 為什麼整張圖的分數用最大值，不用平均？**
瑕疵通常只佔一小塊，平均值會被大量正常區域稀釋；最大值代表「最可疑的那個地方」。

**Q6. 如果 metal_nut 的 k-NN 分數接近 1.0，研究還有意義嗎？**
有。RQ3 的重點是「在很小的記憶庫下還能維持多少」，壓縮曲線的差異會比大記憶庫明顯。
如果之後想加更難的類別，VisA（CC BY 4.0）是可以下載的選項，但請先討論再加。

**Q7. 跑太慢怎麼辦？**
先用 `--config configs/quick.yaml`；或在設定檔調小 `models.knn.memory_ratio`、`models.max_fit_patches`、
`compression.n_candidates`、GA / NSGA-II 的 population 與 generations。

**Q8. 改了設定之後結果怪怪的？**
改了 `data`、`synthetic`、`seed` 或特徵相關設定，要重跑 step 2（step 3 到 5 會印出警告提醒）。

---

## 11. 下一步與注意事項

**下一步**

1. 在自己的電腦跑 step 0 到 4（CNN 特徵），看熱圖和數字合不合理。
2. 跑手工特徵的 step 2 到 4（RQ2）。
3. 跑 step 5（RQ3），看 GA / NSGA-II 的收斂圖。
4. 依結果決定要不要加類別或調整實驗（先討論）。
5. 寫報告（10 頁以內）、做投影片、填貢獻比例。

**兩人分工建議**：A 負責 `src/features`、`src/models`、step 2 到 4 和 RQ1 / RQ2 的報告；
B 負責 `src/optimize`、`src/memory.py`、step 5 和 RQ3 的報告與圖；兩人互相 review 對方的 pull request。

**注意事項**

- 這份程式是在模擬資料上驗證可以跑，真實 metal_nut 的數字請以你們跑出來的為準。
- 繳交前確認課程對 AI 輔助的規定，必要時在報告註明。
- 兩個人都要能解釋每一個檔案在做什麼（這份文件就是為此準備的）。
- MVTec AD 授權為 CC BY-NC-SA 4.0（非商業用途），課程專案可以用，報告要引用 Bergmann et al. (CVPR 2019)。
