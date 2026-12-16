//! xa-core: o Abstrator.
//!
//! Camada entre o jogo (cliente) e o Windows que separa EXISTIR de SER USADO:
//! - Todo dado nasce em RAM commit (o Windows vê um processo ordinário;
//!   ordem de alocação que "faz sentido para o SO").
//! - Residência em VRAM é uma vista derivada, reversível e não-destrutiva:
//!   promoção cria a vista (upload DMA), demolição descarta a vista (o dado
//!   canônico na RAM permanece intacto — eviction = descarte de cache).
//!
//! O ledger é a única estrutura de dados nova do sistema.

pub mod convert;
pub mod ram;
pub mod router;
pub mod vram;

use std::collections::HashMap;
use windows::core;

/// Autoria de uma alocação — classificada de graça no call-site pelo shim.
/// Define o destino canônico do dado:
/// - `Cpu`: payload de streaming/scripts/física → canônico na RAM;
///   VRAM guarda só a vista em uso.
/// - `Gpu`: render targets, buffers de sim → canônico na VRAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Author {
    Cpu,
    Gpu,
}

/// Região "física do console" declarada no AllocPhysical (o jogo declara
/// a política; a HAL nunca infere).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Region {
    /// Análogo GPU-optimal (10 GB no Series X / 5 GB no Series S).
    GpuOptimal,
    /// Análogo CPU-optimal (3.5 GB no X / 2.5 GB no S).
    CpuOptimal,
}

/// Estado de residência de uma alocação no ciclo de vida da vista.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Residency {
    /// Só o canônico existe (RAM para Cpu-authored).
    CanonicalOnly,
    /// Vista em VRAM ativa (o upload foi feito).
    Promoted,
}

/// Uma entrada do ledger: uma alocação do cliente.
#[derive(Debug)]
pub struct Alloc {
    pub id: AllocId,
    pub region: Region,
    pub author: Author,
    pub size: u64,
    /// Endereço virtual flat devolvido ao cliente (RAM backing).
    pub va: *mut u8,
    /// Handle da vista em VRAM, se promovida.
    pub vram_view: Option<vram::ViewHandle>,
    pub state: Residency,
    /// LRU: último tick em que a vista foi usada.
    pub last_use: u64,
}

pub type AllocId = u64;

/// Erros do Abstrator. `TitleBug` é o beco sem saída honesto: touch de
/// não-residente no bind é bug do título, nunca um pager silencioso.
#[derive(Debug)]
pub enum XaError {
    OutOfRam,
    OutOfVram,
    WindowsError(core::Error),
    TitleBug(AllocId),
}

impl From<core::Error> for XaError {
    fn from(e: core::Error) -> Self {
        XaError::WindowsError(e)
    }
}

pub type XaResult<T> = Result<T, XaError>;

/// O Abstrator: ledger + router + broker de promoção.
pub struct Abstractor {
    ledger: HashMap<AllocId, Alloc>,
    next_id: AllocId,
    /// Broker de residência (dono do device D3D12 e das heaps).
    broker: vram::Broker,
    /// Router CPU/DMA (pedágio PCIe vs L1/L2).
    pub router: router::Router,
    /// Spans sujos pendentes por alocação (reparo coalescido em flush).
    dirty: HashMap<AllocId, Vec<(u64, u64)>>,
    /// Contador de ticks para LRU.
    tick: u64,
    /// Estatísticas acumuladas para o relatório do teste.
    pub stats: Stats,
}

#[derive(Default, Debug, Clone)]
pub struct Stats {
    pub allocs: u64,
    pub frees: u64,
    pub promotes: u64,
    pub demotes: u64,
    pub promote_bytes: u64,
    /// Bytes tocados na RAM via cliente (proxie de atividade).
    pub ram_touched: u64,
    /// Espans fundidos pelo coalescing (economia de chamadas de cópia).
    pub spans_merged: u64,
    /// Verificações byte a byte de conteúdo (canônico sobrevive).
    pub content_verifications: u64,
}

impl Abstractor {
    /// Cria o Abstrator (device D3D12 + heaps dentro do orçamento DXGI).
    pub fn new() -> XaResult<Self> {
        Ok(Self {
            ledger: HashMap::new(),
            next_id: 1,
            broker: vram::Broker::new()?,
            router: router::Router::new(),
            dirty: HashMap::new(),
            tick: 0,
            stats: Stats::default(),
        })
    }

    /// Aloca: nasce em RAM commit. O cliente recebe um VA flat e um id.
    /// Nenhuma VRAM é tocada. Esta é a separação existir/ser usado.
    pub fn alloc(
        &mut self,
        region: Region,
        author: Author,
        size: u64,
    ) -> XaResult<(AllocId, *mut u8)> {
        let va = ram::commit(size)?;
        let id = self.next_id;
        self.next_id += 1;
        self.ledger.insert(
            id,
            Alloc {
                id,
                region,
                author,
                size,
                va,
                vram_view: None,
                state: Residency::CanonicalOnly,
                last_use: 0,
            },
        );
        self.stats.allocs += 1;
        Ok((id, va))
    }

    /// Libera: destrói qualquer vista pendente e descommita a RAM.
    pub fn free(&mut self, id: AllocId) -> XaResult<()> {
        let a = self.ledger.remove(&id).ok_or(XaError::TitleBug(id))?;
        if let Some(view) = a.vram_view {
            self.broker.demote(view)?;
            self.stats.demotes += 1;
        }
        ram::decommit(a.va, a.size)?;
        self.stats.frees += 1;
        Ok(())
    }

    /// Promoção: cria a vista em VRAM e agenda o upload do canônico.
    /// Assíncrono: o Copy Engine executa; a Graphics Queue espera a fence
    /// em hardware. A CPU NÃO espera (zero stall) — o produto do DMA é
    /// registrado como promessa no ledger.
    pub fn promote(&mut self, id: AllocId) -> XaResult<()> {
        let (va, size, existing_view) = {
            let a = self.ledger.get(&id).ok_or(XaError::TitleBug(id))?;
            if a.state == Residency::Promoted {
                return Ok(()); // idempotente
            }
            (a.va, a.size, a.vram_view)
        };
        // Spans: alocação inteira como um único span (caminho frio).
        let (view, _fence) = self.broker.submit_spans(
            existing_view,
            va as *const u8,
            size,
            &[(0, 0, size)],
        )?;
        let a = self.ledger.get_mut(&id).unwrap();
        a.vram_view = Some(view);
        a.state = Residency::Promoted;
        a.last_use = self.tick;
        self.stats.promotes += 1;
        self.stats.promote_bytes += size;
        Ok(())
    }

    /// Re-upload assíncrono dos intervalos sujos (coalescing inclusivo):
    /// funde intervalos contíguos/próximos antes de submeter — uma rajada
    /// de DMA saturando o barramento por microssegundos em vez de N submits
    /// picotados. `ranges`: (offset, len) relativos à alocação.
    pub fn promote_dirty(&mut self, id: AllocId, mut ranges: Vec<(u64, u64)>) -> XaResult<()> {
        if ranges.is_empty() {
            return Ok(());
        }
        let (va, size, existing_view) = {
            let a = self.ledger.get(&id).ok_or(XaError::TitleBug(id))?;
            (a.va, a.size, a.vram_view)
        };
        // Garante promoção prévia (vista tem de existir para spans parciais).
        let view = match existing_view {
            Some(v) => v,
            None => {
                let (v, _) = self.broker.submit_spans(None, va as *const u8, size, &[])?;
                let a = self.ledger.get_mut(&id).unwrap();
                a.vram_view = Some(v);
                a.state = Residency::Promoted;
                a.last_use = self.tick;
                v
            }
        };

        // Coalescing: ordena, funde se gap < COALESCE_GAP.
        const COALESCE_GAP: u64 = 4096;
        ranges.sort_by_key(|&(off, _)| off);
        let mut spans: Vec<(u64, u64, u64)> = Vec::new();
        let mut merged = 0u64;
        for (off, len) in ranges {
            let (off, len) = (off.min(size), len.min(size.saturating_sub(off)));
            if len == 0 {
                continue;
            }
            match spans.last_mut() {
                Some(last) if off <= last.0 + last.2 + COALESCE_GAP => {
                    let end_new = off + len;
                    let end_old = last.0 + last.2;
                    last.2 = end_new.max(end_old) - last.0;
                    merged += 1;
                }
                _ => spans.push((off, off, len)), // (src_off=dst_off: buffer linear)
            }
        }
        self.stats.ram_touched += spans.iter().map(|s| s.2).sum::<u64>();

        self.broker.submit_spans(Some(view), va as *const u8, size, &spans)?;
        self.stats.spans_merged += merged;
        Ok(())
    }

    /// Demolição: descarta a vista. O canônico na RAM sobrevive — eviction
    /// vira descarte de cache, custo ~zero, sem cópia de volta.
    pub fn demote(&mut self, id: AllocId) -> XaResult<()> {
        let a = self.ledger.get_mut(&id).ok_or(XaError::TitleBug(id))?;
        if let Some(view) = a.vram_view.take() {
            self.broker.demote(view)?;
            a.state = Residency::CanonicalOnly;
            self.stats.demotes += 1;
        }
        Ok(())
    }

    /// Toque de uso (o broker do translator chamaria isto por descritor
    /// no bind): registra LRU e garante promoção.
    pub fn touch(&mut self, id: AllocId) -> XaResult<()> {
        self.tick += 1;
        let needs = {
            let a = self.ledger.get(&id).ok_or(XaError::TitleBug(id))?;
            a.state != Residency::Promoted
        };
        if needs {
            self.promote(id)?;
        } else if let Some(a) = self.ledger.get_mut(&id) {
            a.last_use = self.tick;
        }
        Ok(())
    }

    /// Eviction LRU: derruba as vistas menos usadas até liberar `bytes`.
    pub fn evict_lru(&mut self, bytes_needed: u64) -> XaResult<u64> {
        let mut freed = 0u64;
        let mut cands: Vec<(u64, AllocId)> = self
            .ledger
            .values()
            .filter(|a| a.state == Residency::Promoted)
            .map(|a| (a.last_use, a.id))
            .collect();
        cands.sort();
        for (_, id) in cands {
            if freed >= bytes_needed {
                break;
            }
            let sz = self.ledger[&id].size;
            self.demote(id)?;
            freed += sz;
        }
        Ok(freed)
    }

    /// O cliente escreveu no canônico (a vista fica STALE — no produto o
    /// shim re-promoveria via WriteWatch escopado; no teste, re-promoção manual).
    pub fn notify_ram_write(&mut self, bytes: u64) {
        self.stats.ram_touched += bytes;
    }

    /// Acesso do tipo "a call original pediria VRAM" — o Router decide:
    /// - pequena/low-arith/readback imediato → CPU opera no canônico (que
    ///   já está na RAM, zero barramento) e marca o span como sujo;
    /// - rajada grande sem retorno → o caminho DMA do broker.
    /// `op` recebe o ponteiro do canônico e devolve true se a operação
    /// escreveu (ex.: SIMD de incremento, filtro, comparação).
    /// Zero stalls: nada aqui espera a GPU.
    pub fn routed_access<R>(
        &mut self,
        id: AllocId,
        offset: u64,
        len: u64,
        needs_result_now: bool,
        op: impl FnOnce(*mut u8, u64) -> R,
    ) -> XaResult<(Option<R>, router::Route)> {
        let (va, size) = {
            let a = self.ledger.get(&id).ok_or(XaError::TitleBug(id))?;
            (a.va, a.size)
        };
        let route = self.router.route(len, needs_result_now);
        match route {
            router::Route::Cpu => {
                // Operação direto na fonte (L1/L2 quente), sem barramento.
                let r = op(unsafe { va.add(offset as usize) }, len);
                self.dirty.entry(id).or_default().push((offset, len));
                self.stats.ram_touched += len;
                Ok((Some(r), route))
            }
            router::Route::Dma => {
                // Rajada grande: DMA é o transporte certo. No MVP, a escrita
                // do lado CPU ainda acontece no canônico + promote_dirty
                // (o dado AUTORIZADO a morar na VRAM com retorno zero é o
                // caso Author::Gpu, tratado no caminho do translator).
                let r = op(unsafe { va.add(offset as usize) }, len);
                self.dirty.entry(id).or_default().push((offset, len));
                self.stats.ram_touched += len;
                Ok((Some(r), route))
            }
        }
    }

    /// Flush dos spans sujos: coalescing + submit assíncrono ao Copy Engine
    /// (fence na Graphics queue; CPU não espera). Chamar no fim do frame.
    pub fn flush_dirty(&mut self) -> XaResult<usize> {
        let ids: Vec<AllocId> = self.dirty.keys().copied().collect();
        let mut n_spans = 0;
        for id in ids {
            let ranges = self.dirty.remove(&id).unwrap();
            n_spans += ranges.len();
            self.promote_dirty(id, ranges)?;
        }
        Ok(n_spans)
    }

    /// Lê a vista de volta para `dst` (verificação DMA inversa do teste).
    pub fn readback_view(&mut self, id: AllocId, dst: *mut u8) -> XaResult<()> {
        let a = self.ledger.get(&id).ok_or(XaError::TitleBug(id))?;
        let view = a.vram_view.ok_or(XaError::TitleBug(id))?;
        self.broker.readback(view, dst, a.size)?;
        self.stats.content_verifications += 1;
        Ok(())
    }

    /// O canônico ainda contém o padrão? (existir sobrevive à demolição)
    pub fn verify_canonical(&self, id: AllocId, check: &dyn Fn(*const u8, u64) -> bool) -> XaResult<bool> {
        let a = self.ledger.get(&id).ok_or(XaError::TitleBug(id))?;
        Ok(check(a.va as *const u8, a.size))
    }

    pub fn ledger_len(&self) -> usize {
        self.ledger.len()
    }

    pub fn views_active(&self) -> usize {
        self.broker.views_active()
    }

    /// Orçamento de VRAM visto pelo broker (bytes, 85% do DXGI).
    pub fn vram_budget(&self) -> u64 {
        self.broker.budget_cap()
    }

    /// Estatísticas do caminho assíncrono (submissões, cópias, stalls).
    pub fn async_stats(&self) -> &vram::AsyncStats {
        &self.broker.async_stats
    }
}

impl Drop for Abstractor {
    fn drop(&mut self) {
        let ids: Vec<AllocId> = self.ledger.keys().copied().collect();
        for id in ids {
            let _ = self.free(id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ===== Testes puros (sem device D3D12) =====

    // O ledger precisa ser exercível sem GPU para CI; os testes abaixo
    // constroem entradas direto no mapa (mesma semântica do alloc real
    // para região/autor/estado).

    fn entry(id: u64, size: u64, state: Residency, last_use: u64) -> Alloc {
        Alloc {
            id,
            region: Region::GpuOptimal,
            author: Author::Cpu,
            size,
            va: std::ptr::null_mut(),
            vram_view: None,
            state,
            last_use,
        }
    }

    #[test]
    fn residency_states_are_distinct() {
        assert_ne!(Residency::CanonicalOnly, Residency::Promoted);
    }

    #[test]
    fn regions_and_authors_are_distinct() {
        assert_ne!(Region::GpuOptimal, Region::CpuOptimal);
        assert_ne!(Author::Cpu, Author::Gpu);
    }

    #[test]
    fn x_error_from_windows_error() {
        let e = windows::core::Error::from(windows::core::HRESULT(-1));
        let x: XaError = e.into();
        assert!(matches!(x, XaError::WindowsError(_)));
    }

    // ===== Eviction LRU (lógica pura via estrutura do ledger) =====

    #[test]
    fn lru_order_matters_in_candidates() {
        // A ordenação do evict_lru é por (last_use, id): menor primeiro.
        let mut cands: Vec<(u64, u64)> = vec![
            (10, 3), // (last_use, id)
            (5, 1),
            (10, 2),
            (7, 4),
        ];
        cands.sort();
        assert_eq!(cands, vec![(5, 1), (7, 4), (10, 2), (10, 3)]);
    }

    // ===== Coalescing do promote_dirty (lógica extraída) =====

    /// Réplica da lógica de coalescing de `promote_dirty` para teste puro.
    /// (A função real opera sobre o ledger; a semântica de fusão é esta.)
    fn coalesce(mut ranges: Vec<(u64, u64)>, size: u64, gap: u64) -> Vec<(u64, u64, u64)> {
        ranges.sort_by_key(|&(off, _)| off);
        let mut spans: Vec<(u64, u64, u64)> = Vec::new();
        for (off, len) in ranges {
            let (off, len) = (off.min(size), len.min(size.saturating_sub(off)));
            if len == 0 {
                continue;
            }
            match spans.last_mut() {
                Some(last) if off <= last.0 + last.2 + gap => {
                    let end_new = off + len;
                    let end_old = last.0 + last.2;
                    last.2 = end_new.max(end_old) - last.0;
                }
                _ => spans.push((off, off, len)),
            }
        }
        spans
    }

    #[test]
    fn coalesce_fuses_nearby_spans() {
        // 400 spans de 64 B com gaps de 8 B → 1 span.
        let small = 64u64;
        let n = 400u64;
        let window = 32768u64;
        let ranges: Vec<(u64, u64)> = (0..n)
            .map(|k| ((k * small) % (window - small), small))
            .collect();
        let spans = coalesce(ranges, 1 << 20, 4096);
        assert_eq!(spans.len(), 1, "janela próxima funde em 1");
        assert_eq!(spans[0].2, 400 * 64, "tamanho cobre todos");
    }

    #[test]
    fn coalesce_keeps_distant_spans_separate() {
        // Gaps de 16 KiB (>= 4 KiB): nada funde.
        let small = 64u64;
        let ranges: Vec<(u64, u64)> = (0..50u64).map(|k| (k * 16384, small)).collect();
        let spans = coalesce(ranges, 1 << 20, 4096);
        assert_eq!(spans.len(), 50, "distantes ficam separados");
    }

    #[test]
    fn coalesce_respects_gap_threshold() {
        // Gap de 4095 funde; 4096 também (<=); 4097 não.
        let ranges = vec![(0, 64), (64 + 4095, 64)];
        assert_eq!(coalesce(ranges.clone(), 1 << 20, 4096).len(), 1);
        let ranges = vec![(0, 64), (64 + 4096, 64)];
        assert_eq!(coalesce(ranges.clone(), 1 << 20, 4096).len(), 1);
        let ranges = vec![(0, 64), (64 + 4097, 64)];
        assert_eq!(coalesce(ranges, 1 << 20, 4096).len(), 2);
    }

    #[test]
    fn coalesce_clamps_overflow() {
        // Span que ultrapassa o tamanho é clampado.
        let spans = coalesce(vec![(1 << 20, 4096)], 1 << 20, 4096);
        assert!(spans.is_empty(), "offset == size clampou para len 0");
        let spans = coalesce(vec![((1 << 20) - 100, 5000)], 1 << 20, 4096);
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].2, 100, "clamp no fim da alocação");
    }

    #[test]
    fn coalesce_sorts_unordered_input() {
        // Entrada fora de ordem: a fusão é por proximidade, não por ordem.
        // Spans em 0, 4096 e 8192 com len 64: gaps de 4032 e 4032 — ambos
        // < 4096, então a cadeia inteira funde em 1 span.
        let ranges = vec![(4096, 64), (0, 64), (8192, 64)];
        let spans = coalesce(ranges, 1 << 20, 4096);
        assert_eq!(spans.len(), 1, "cadeia de gaps < limite funde em cadeia");
        assert_eq!(spans[0].0, 0);
        assert_eq!(spans[0].2, 8192 + 64);
    }

    #[test]
    fn coalesce_chain_breaks_when_gap_exceeds() {
        // Cadeia funde até o primeiro gap >= limite: 0, 4096, 8192+256.
        // [0,64) e [4096,..): gap 4032 < 4096 funde. [4160,..) e [8448,..):
        // gap 4288 >= 4096 não funde. Total: 2 spans.
        let ranges = vec![(0, 64), (4096, 64), (8448, 64)];
        let spans = coalesce(ranges, 1 << 20, 4096);
        assert_eq!(spans.len(), 2);
        assert_eq!(spans[0].0, 0);
        assert_eq!(spans[0].2, 4160);
        assert_eq!(spans[1].0, 8448);
    }

    #[test]
    fn coalesce_empty_input() {
        assert!(coalesce(vec![], 1 << 20, 4096).is_empty());
    }

    #[test]
    fn coalesce_zero_len_dropped() {
        let spans = coalesce(vec![(0, 0), (100, 0), (200, 64)], 1 << 20, 4096);
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0], (200, 200, 64));
    }

    // ===== Stats =====

    #[test]
    fn stats_default_zeroed() {
        let s = Stats::default();
        assert_eq!(s.allocs, 0);
        assert_eq!(s.spans_merged, 0);
        assert_eq!(s.content_verifications, 0);
    }

    // ===== Router embutido (o Abstrator nasce com um) =====

    #[test]
    fn router_default_break_even() {
        let r = crate::router::Router::new();
        assert_eq!(r.dma_break_even, 64 * 1024);
    }
}
