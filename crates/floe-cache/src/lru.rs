use std::any::Any;
use std::collections::HashMap;
use std::hash::Hash;
use std::sync::Arc;

/// Byte-accounting trait for values stored in [`ByteBoundedLru`].
pub(crate) trait RamCacheValue {
    fn byte_len(&self) -> usize;
}

impl RamCacheValue for bytes::Bytes {
    #[inline]
    fn byte_len(&self) -> usize {
        self.len()
    }
}

#[allow(dead_code)]
#[derive(Clone)]
pub(crate) struct AnyRamValue {
    pub bytes_len: usize,
    pub value: Arc<dyn Any + Send + Sync>,
}

impl RamCacheValue for AnyRamValue {
    #[inline]
    fn byte_len(&self) -> usize {
        self.bytes_len
    }
}

/// Intrusive-index doubly-linked LRU cache with exact byte capacity accounting and zero `unsafe`.
pub(crate) struct ByteBoundedLru<K, V = bytes::Bytes> {
    capacity_bytes: u64,
    bytes_used: u64,
    map: HashMap<K, usize>,
    nodes: Vec<Option<Node<K, V>>>,
    free_slots: Vec<usize>,
    head: Option<usize>, // Most recently used
    tail: Option<usize>, // Least recently used
}

struct Node<K, V> {
    key: K,
    value: V,
    prev: Option<usize>,
    next: Option<usize>,
}

impl<K: Eq + Hash + Clone, V: Clone + RamCacheValue> ByteBoundedLru<K, V> {
    pub fn new(capacity_bytes: u64) -> Self {
        Self {
            capacity_bytes,
            bytes_used: 0,
            map: HashMap::new(),
            nodes: Vec::new(),
            free_slots: Vec::new(),
            head: None,
            tail: None,
        }
    }

    pub fn bytes_used(&self) -> u64 {
        self.bytes_used
    }

    pub fn get(&mut self, key: &K) -> Option<V> {
        let idx = *self.map.get(key)?;
        self.move_to_front(idx);
        self.nodes.get(idx)?.as_ref().map(|n| n.value.clone())
    }

    pub fn insert(&mut self, key: K, value: V) {
        let len = value.byte_len() as u64;
        if self.capacity_bytes == 0 || len > self.capacity_bytes {
            return;
        }

        if let Some(&existing_idx) = self.map.get(&key) {
            if let Some(node) = self.nodes[existing_idx].as_mut() {
                self.bytes_used = self.bytes_used.saturating_sub(node.value.byte_len() as u64);
                node.value = value;
                self.bytes_used = self.bytes_used.saturating_add(len);
            }
            self.move_to_front(existing_idx);
            self.evict_to_fit();
            return;
        }

        while self.bytes_used.saturating_add(len) > self.capacity_bytes {
            if !self.pop_tail() {
                break;
            }
        }

        let old_head = self.head;
        let new_node = Node {
            key: key.clone(),
            value,
            prev: None,
            next: old_head,
        };

        let idx = if let Some(slot) = self.free_slots.pop() {
            self.nodes[slot] = Some(new_node);
            slot
        } else {
            self.nodes.push(Some(new_node));
            self.nodes.len() - 1
        };

        if let Some(h) = old_head {
            if let Some(h_node) = self.nodes[h].as_mut() {
                h_node.prev = Some(idx);
            }
        } else {
            self.tail = Some(idx);
        }
        self.head = Some(idx);
        self.map.insert(key, idx);
        self.bytes_used = self.bytes_used.saturating_add(len);
    }

    pub fn clear(&mut self) {
        self.bytes_used = 0;
        self.map.clear();
        self.nodes.clear();
        self.free_slots.clear();
        self.head = None;
        self.tail = None;
    }

    fn evict_to_fit(&mut self) {
        while self.bytes_used > self.capacity_bytes {
            if !self.pop_tail() {
                break;
            }
        }
    }

    fn pop_tail(&mut self) -> bool {
        let Some(tail_idx) = self.tail else {
            return false;
        };
        let Some(node) = self.nodes[tail_idx].take() else {
            return false;
        };
        self.map.remove(&node.key);
        self.bytes_used = self.bytes_used.saturating_sub(node.value.byte_len() as u64);
        self.tail = node.prev;
        if let Some(new_tail) = self.tail {
            if let Some(nt) = self.nodes[new_tail].as_mut() {
                nt.next = None;
            }
        } else {
            self.head = None;
        }
        self.free_slots.push(tail_idx);
        true
    }

    fn move_to_front(&mut self, idx: usize) {
        if self.head == Some(idx) {
            return;
        }
        let (prev, next) = match self.nodes.get(idx).and_then(|n| n.as_ref()) {
            Some(n) => (n.prev, n.next),
            None => return,
        };

        if let Some(p) = prev {
            if let Some(pn) = self.nodes[p].as_mut() {
                pn.next = next;
            }
        }
        if let Some(n) = next {
            if let Some(nn) = self.nodes[n].as_mut() {
                nn.prev = prev;
            }
        } else {
            self.tail = prev;
        }

        let old_head = self.head;
        if let Some(node) = self.nodes[idx].as_mut() {
            node.prev = None;
            node.next = old_head;
        }
        if let Some(h) = old_head {
            if let Some(hn) = self.nodes[h].as_mut() {
                hn.prev = Some(idx);
            }
        }
        self.head = Some(idx);
        if self.tail.is_none() {
            self.tail = Some(idx);
        }
    }
}
