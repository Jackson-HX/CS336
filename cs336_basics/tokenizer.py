from collections.abc import Iterable, Iterator

import regex as re
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

import pickle

class Tokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ):
        self.merges = merges # [(merg1, merg2)]
        if special_tokens is None:
          special_tokens = []
        self.special_tokens = special_tokens
        if len(special_tokens) > 0:
          # expand ID to include special_tokens
          id = len(vocab)
          for special_token in special_tokens:
            encoded = special_token.encode("utf-8")
            if not encoded in vocab.values():
              vocab[id] = special_token.encode("utf-8")
              id += 1
          
        self.vocab = vocab # ID -> bytes
        self.reversed_vocab = {value: key for key, value in self.vocab.items()}  # bytes -> ID vocab for fast retrieval
        self.pair_collection = {pair: idx for idx, pair in enumerate(self.merges)} # pair -> rank for fast retrieval

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str,
        merges_filepath: str,
        special_tokens: list[str] | None = None,
    ):
        myvo = {}
        with open(vocab_filepath, "rb") as f:
          myvo = pickle.load(f)
        
        mymerg = []
        with open(merges_filepath, "rb") as f:
          mymerg = pickle.load(f)
        return cls(myvo, mymerg, special_tokens)

    def encode(self, text: str) -> list[int]:
      
      special_tokens = self.special_tokens
      
      # step 1: separate special tokens and pre-tokenize  
      if len(special_tokens) > 0:
        escaped = [re.escape(special_token) for special_token in sorted(special_tokens, key=len, reverse=True)] 
        joined_pattern = "|".join(escaped)
        text = re.split(r"(" + joined_pattern + ")", text)
      else:
        text = [text]
      
      pretokenized_str = [re.findall(PAT, single_str) if single_str not in special_tokens else [single_str] for single_str in text]
      pretokenized_str = [item for group in pretokenized_str for item in group]
      
      current = [pretoken.encode("utf-8") for pretoken in pretokenized_str]
      bytes_list = []
      for stream in current:
        # special token handling
        if stream.decode("utf-8") in special_tokens:
          bytes_list.append([stream])
          continue;
        
        temp_list = []
        for byte in stream:
          temp_list.append(bytes([byte]))
        bytes_list.append(temp_list)
      
      # step 2: each pre-token, apply learned merges
      for pretoken_stream in bytes_list:
      
        # special token handling
        if len(pretoken_stream)==1 and pretoken_stream[0].decode("utf-8") in special_tokens:
          continue;
      
        found = True
        while found:
          found = False
          
          '''
          for (fir, sec) in self.merges:
          
            idx = 0
            while idx < len(pretoken_stream)-1:
              if fir==pretoken_stream[idx] and sec==pretoken_stream[idx+1]:
                found = True
                merged = pretoken_stream[idx] + pretoken_stream[idx+1]
                pretoken_stream[idx] = merged
                del pretoken_stream[idx+1]
              idx += 1
          '''
          idx = 0
          smallest_rank = float("inf")
          smallest_idx = -1
          merged = []
          while idx < len(pretoken_stream)-1:
            if (pretoken_stream[idx], pretoken_stream[idx+1]) in self.pair_collection.keys():
              found = True
              merged = pretoken_stream[idx] + pretoken_stream[idx+1] if self.pair_collection[(pretoken_stream[idx], pretoken_stream[idx+1])] < smallest_rank else merged
              smallest_idx = idx if self.pair_collection[(pretoken_stream[idx], pretoken_stream[idx+1])] < smallest_rank else smallest_idx
              smallest_rank = min(smallest_rank, self.pair_collection[(pretoken_stream[idx], pretoken_stream[idx+1])])
            idx += 1
          
          # update eventual merged pair
          if found:
            pretoken_stream[smallest_idx] = merged
            del pretoken_stream[smallest_idx+1]
      
      # step 3: map final byte tokens to IDs
      answer = []
      for pretoken_stream in bytes_list:
        for temp_byte in pretoken_stream:
          if temp_byte in self.reversed_vocab:
            answer.append(self.reversed_vocab[temp_byte])
      
      return answer
      

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
      for text in iterable:
        ret = self.encode(text)
        for tmp in ret:
          yield(tmp)

    def decode(self, ids: list[int]) -> str:
        byte_stream = b''
        for id in ids:
          byte_stream += self.vocab[id]
        result = byte_stream.decode('utf-8', errors='replace')          
        return result
