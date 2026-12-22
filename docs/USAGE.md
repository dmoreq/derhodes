# Usage guide

This guide covers the Python API, the command line, and the errors to expect. All examples show the output of deRhodes 0.4.0 with the default corpus. See the [README](../README.md#installation) for installation.

## 1. Python API

```python
from derhodes import Model

model = Model.load()
model.restore("toi yeu viet nam")  # 'tôi yêu việt nam'
```

| Call | Description |
|---|---|
| `Model.load(directory=None)` | Loads the tables. The default is `derhodes/data/` in the installed package or clone. Raises `FileNotFoundError` if the corpus has not been built. |
| `model.restore(text, case="preserve")` | Returns the restored text and copies the letter case of the input. |
| `model.restore(text, case="correct")` | Also decides letter case from corpus statistics. |

- **Load the model once.** Loading takes about 7 seconds, so keep one instance for the life of the process.
- **The first `case="correct"` call is slow.** It loads further tables, which takes about 6 seconds and raises peak memory from 1.2 GB to 2.4 GB.
- **Pass one sentence or paragraph at a time.** Each call is decoded as a single sequence.

## 2. Command line

The `derhodes` command reads standard input and writes one restored line for each input line.

```bash
echo "toi yeu viet nam" | derhodes                  # tôi yêu việt nam
echo "toi o ha noi" | derhodes --case correct       # Tôi ở Hà Nội
derhodes < input.txt > output.txt
derhodes --accuracy reference.txt                   # grade against accented text
```

| Option | Description |
|---|---|
| `--data DIR` | Corpus directory |
| `--case {preserve,correct}` | Letter case handling; the default is `preserve` |
| `--accuracy FILE` | Removes the marks from `FILE`, restores them, and prints token accuracy |

## 3. Behaviour

### 3.1 What is preserved

| Input | Output | Preserved |
|---|---|---|
| `CONG TY TNHH MOT THANH VIEN` | `CÔNG TY TNHH MỘT THÀNH VIÊN` | Capital letters |
| `xem tai https://example.com/tin-tuc` | `xem tại https://example.com/tin-tuc` | URLs |
| `Hop dong so 02/HD/2025` | `Hợp đồng số 02/HD/2025` | Numbers and codes |
| `Arsenal va Boeing da ky ket` | `Arsenal và Boeing đã ký kết` | Foreign names that are not Vietnamese syllables |

Spaces, tabs and line breaks are copied exactly.

### 3.2 What is changed

**Existing marks are ignored.** The decoder removes all marks and decides every word again. Correct text can become wrong:

| Input | Output |
|---|---|
| `chào bạn` | `chào bán` |

Do not run deRhodes on text that is already accented. If a document is partly accented, pass only the unaccented passages.

**Tone placement is normalized.** The output uses the older convention: `hoà bình` becomes `hòa bình`.

## 4. Known errors

### 4.1 Words next to numbers

A number has no accented forms, so it interrupts the context. The decoder restarts after it, and common cases are correct:

| Input | Output |
|---|---|
| `tang 12.5% trong nam 2025` | `tăng 12.5% trong năm 2025` |
| `dien thoai so 12` | `điện thoại số 12` |
| `quy 4 nam 2025` | `quy 4 năm 2025` (wrong: `quý`) |

Check the words directly before and after numbers in important text.

### 4.2 Short inputs

With little context, the most frequent reading wins:

| Input | Output | Correct |
|---|---|---|
| `chao ban` | `chào bán` | No, `chào bạn` |
| `cam on ban` | `cảm ơn bạn` | Yes |
| `ban co khoe khong` | `bạn có khỏe không` | Yes |

This affects chat messages and greetings most.

### 4.3 Names

Vietnamese and foreign names that match a common word are often changed:

| Input | Output | Correct |
|---|---|---|
| `Tom den nha toi` | `Tởm đến nhà tôi` | No, `Tom` |
| `toi gap Tom hom qua` | `tôi gặp Tom hôm qua` | Yes |
| `ong Hai va ba Thanh` | `ông Hải và bà Thanh` | Yes |
| `ong hai va ba thanh` | `ông hải và ba thành` | No, `bà thanh` |

Keep the capital letters in the input. Inside a sentence, they help the decoder to recognize a name.

### 4.4 Foreign words

A foreign word that is also a Vietnamese syllable can gain marks, and a Vietnamese word next to foreign text has less context:

| Input | Output | Correct |
|---|---|---|
| `machine learning la linh vuc moi` | `machine learning là lĩnh vực môi` | No, `mới` |

### 4.5 Case correction

`case="correct"` can miss parts of names and capitalize ordinary words:

| Input | Output |
|---|---|
| `ong nguyen van thanh la giam doc` | `Ông Nguyễn văn thành là Giám đốc` |
| `ben a va ben b ky hop dong` | `Bên a và bên b ký hợp đồng` |

## 5. Recommendations by text type

| Text | Measured accuracy | Recommendation |
|---|---:|---|
| Legal and official | 98.67% | Suitable. Review it where one word can change the meaning. |
| Encyclopedic | 96.62% | Suitable. Check names. |
| Conversational | 96.05% to 97.24% | Suitable for full sentences. Check short messages. |
| News and narrative | 92.82% | Review the output, especially names. |

At 97% token accuracy, a 20-word sentence contains 0.6 errors on average. [EVALUATION.md](EVALUATION.md) gives the data behind this table.

## 6. Use without the trigram table

Delete `derhodes/data/tri.trie` to use the bigram decoder. It is faster and needs less memory, but it was 1.2 to 1.6 points less accurate when the trigram table was introduced. Run `scripts/fetch_corpus.sh` again to rebuild the table.
