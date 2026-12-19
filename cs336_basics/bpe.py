# scaffolding

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

from pathlib import Path
import regex as re
from cs336_basics.pretokenization_example import find_chunk_boundaries
from math import ceil
import os
import heapq

class MaxItem:
    def __init__(self, value):
        self.value = value

    def __lt__(self, other):
        return self.value > other.value

# major tokenizer
def my_train_bpe(input_path, vocab_size, special_tokens):

  global_dict = {} # frequency table
  vocab = {} # ID -> byte piece
  pretoken_sequence_cnt = {} # pretoken byte pieces frequency 
  adjacent_pairs = {}
  merge_list = []
  pretoken_dict = {} # ID -> pretoken sequence current state
  pq = []
  
  # step 1: retrieve file and pre-tokenize all segments
  # from pathlib import Path
  # content = Path(input_path).read_text(encoding="utf-8")
  
  with open(input_path, "rb") as f:
    file_size = os.fstat(f.fileno()).st_size
    chunk_count = max(1, ceil(file_size / (25 * 1024 * 1024)))
    boundaries = find_chunk_boundaries(
        f, chunk_count, b"<|endoftext|>"
    )
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        f.seek(start)
        content = f.read(end - start).decode("utf-8", errors="ignore")
  
        escaped = [re.escape(special_token) for special_token in special_tokens]  
        content = re.split("|".join(escaped), content)
        # pretokenized_str = [re.findall(PAT, single_str) for single_str in content]
  
        # step 2: for each segment, count the initial pre-tokens into global dict
        for string in content: 
          for match in re.finditer(PAT, string):
            pretoken = match.group()
            if pretoken in global_dict:
              global_dict[pretoken] += 1
            else:
              global_dict[pretoken] = 1
  
  # assign pretoken -> freq
  # an extra dict recording each pretoken state given their ID as fixed
  pretoken_dict_id = 0
  for key, val in global_dict.items():
    encoded = key.encode("utf-8")
    tup = []
    for byte in encoded:
      tup.append(bytes([byte]))
    tup = tuple(tup)
    pretoken_dict[pretoken_dict_id] = tup
    pretoken_sequence_cnt[pretoken_dict_id] = val
    pretoken_dict_id += 1
    
  del global_dict
  del content
    
  # step 3: init vocab using 0-255 plus special tokens
  vocab_id = 0
  for i in range(256):
    vocab_id = i
    vocab[vocab_id] = bytes([i])
  vocab_id = 256
  for special_token in special_tokens:
    vocab[vocab_id] = special_token.encode("utf-8")
    vocab_id += 1
  
  adjacent_pairs = {} # pair -> count
  pair_to_pretoken_IDs = {} # pair -> [list of IDs]
  # step 4: temporary adjacent pairing dict for counting N-1 pairs for each entry
  for key, val in pretoken_dict.items():
    # key -> ID, val -> tup/pretoken current sequence
    for i in range(len(val)-1):
      temp_pair = (val[i], val[i+1])
      if temp_pair in adjacent_pairs:
        adjacent_pairs[temp_pair] += pretoken_sequence_cnt[key]
        pair_to_pretoken_IDs[temp_pair].add(key)
      else:
        adjacent_pairs[temp_pair] = pretoken_sequence_cnt[key]
        pair_to_pretoken_IDs[temp_pair] = {key}
  
  for pair, cnt in adjacent_pairs.items():
    heapq.heappush(pq, MaxItem((cnt, pair)))
  
  # Outer loop: keep adjacent pairing or merging
  while len(vocab) < vocab_size:
  
      if len(merge_list) % 1000 == 0:
        print(
            "Merges:", len(merge_list),
            "Heap entries:", len(pq),
            "Active pairs:", len(adjacent_pairs),
            "Heap/active ratio:", round(
                len(pq) / max(1, len(adjacent_pairs)), 2
            ),
            flush=True,
        )
    
      # exit condition 2: if no adjacent pairs
      if len(adjacent_pairs) == 0:
        break;
      
      #max_val = max(adjacent_pairs.values())
      #all_highest = [item for item in adjacent_pairs.items() if item[1] == max_val]
      
      
      candidate_count, candidate_pair = heapq.heappop(pq).value
      while not candidate_pair in adjacent_pairs or not adjacent_pairs[candidate_pair] == candidate_count:
        candidate_count, candidate_pair = heapq.heappop(pq).value
      winner_pair = candidate_pair
  
      # step 5: update the pretoken_freq based on winner pair
      merged_pair = winner_pair[0] + winner_pair[1]
      fir, sec = winner_pair[0], winner_pair[1]
      ids = pair_to_pretoken_IDs[winner_pair].copy()
      touched_pair_set = set()
      
      for id in ids:
        original = pretoken_dict[id]
        o_freq = pretoken_sequence_cnt[id]
        
        # minues the old sequence pair counts and pair_to_pretoken_IDs
        for i in range(len(original)-1):
          adj_pair = (original[i], original[i+1])
          adjacent_pairs[adj_pair] -= o_freq
          if adjacent_pairs[adj_pair] == 0:
            del adjacent_pairs[adj_pair]
          pair_to_pretoken_IDs[adj_pair].discard(id)
          touched_pair_set.add(adj_pair)
          
          
        new_list = []
        i = 0
        while i < len(original):
          # last element appends
          if i==len(original)-1:
            new_list.append(original[i])
            break
        
          if original[i] == fir and original[i+1] == sec:
            new_list.append(merged_pair)              
            i += 2
          else:
            new_list.append(original[i])
            i += 1
        
        pretoken_dict[id] = tuple(new_list)
        
        # based on new_list, readd occurence to pair counts and pair to id set
        for i in range(len(new_list)-1):
          adj_pair = (new_list[i], new_list[i+1])
          if adj_pair not in adjacent_pairs:
            adjacent_pairs[adj_pair] = o_freq
          else:
            adjacent_pairs[adj_pair] += o_freq
          if adj_pair not in pair_to_pretoken_IDs.keys():
            pair_to_pretoken_IDs[adj_pair] = set()
          pair_to_pretoken_IDs[adj_pair].add(id)
          touched_pair_set.add(adj_pair)
        
      # push each touch pair current (cnt, pair)
      for pr in touched_pair_set:
        if pr in adjacent_pairs:
          heapq.heappush(pq, MaxItem((adjacent_pairs[pr], pr))) 
          
      if len(pq) > 2 * len(adjacent_pairs):
        pq = [MaxItem((cntt, prr)) for (prr, cntt) in adjacent_pairs.items()]
        heapq.heapify(pq)
        
      # step 7: record merged_pair into vocab and merge list
      vocab[vocab_id] = merged_pair
      vocab_id += 1
      merge_list.append(winner_pair)
  return (vocab, merge_list)

"""
vocab, merges = run_train_bpe( 
    input_path="../tests/fixtures/tinystories_sample.txt",
    vocab_size=500,
    special_tokens=["<|endoftext|>"]
)

print("Vocabulary size:", len(vocab))
print("Merge count:", len(merges))
print("First five merges:", merges[:5])
"""