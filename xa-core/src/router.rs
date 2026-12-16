//! Router: classifica cada operação entre caminho CPU e caminho DMA.
//!
//! Regra (medida, não adivinhada): o PCIe cobra um pedágio alto por
//! transação + sincronização de fence (~1–2 µs de round-trip) enquanto
//! L1/L2 responde em nanossegundos. Operações pequenas, de baixa
//! aritmética ou com readback imediato vencem na CPU — ainda mais aqui porque
//! o canônico CPU-authored JÁ está na RAM: a rota CPU opera na fonte com zero
//! tráfego de barramento, e a vista em VRAM é reparada preguiçosamente pelo
//! promote_dirty coalescido. O PCIe fica reservado para rajada grande sem
//! retorno imediato (throughput massivo de geometria/pixels/tensores).
//!
//! (Nome herdado: o conceito agora se chama CONVERT — ver `convert.rs`.)

/// Pedágio estimado do PCIe por transação+fence (ns). Calibrado por medida.
pub const DMA_TOLL_NS: u64 = 1_500;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Route {
    /// Opera sobre o canônico em RAM (zero bus); enfileira dirty para o
    /// reparo coalescido da vista.
    Cpu,
    /// Rajada grande sem retorno imediato: Copy Engine + fence na Graphics.
    Dma,
}

pub struct Router {
    /// Tamanho acima do qual o DMA vence (bytes). Calibrável por medida.
    pub dma_break_even: u64,
    pub cpu_ops: u64,
    pub dma_ops: u64,
}

impl Router {
    pub fn new() -> Self {
        Self {
            // 64 KiB: com pedágio ~1.5 µs e DMA ~20 GB/s efetivos, a
            // transferência de 64 KiB custa ~3.2 µs — o pedágio ainda domina
            // abaixo disso.
            dma_break_even: 64 * 1024,
            cpu_ops: 0,
            dma_ops: 0,
        }
    }

    /// Decide a rota. `needs_result_now` = a operação exige o dado de volta
    /// imediatamente (readback): o DMA paga pedágio de ida E volta, então o
    /// break-even dobra.
    pub fn route(&mut self, size: u64, needs_result_now: bool) -> Route {
        let limit = if needs_result_now {
            self.dma_break_even * 2
        } else {
            self.dma_break_even
        };
        let r = if size <= limit { Route::Cpu } else { Route::Dma };
        match r {
            Route::Cpu => self.cpu_ops += 1,
            Route::Dma => self.dma_ops += 1,
        }
        r
    }
}

impl Default for Router {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn below_break_even_goes_cpu() {
        let mut r = Router::new();
        assert_eq!(r.route(64 * 1024, false), Route::Cpu);
        assert_eq!(r.route(1, false), Route::Cpu);
    }

    #[test]
    fn above_break_even_goes_dma() {
        let mut r = Router::new();
        assert_eq!(r.route(64 * 1024 + 1, false), Route::Dma);
        assert_eq!(r.route(2 << 20, false), Route::Dma);
    }

    #[test]
    fn needs_result_now_doubles_limit() {
        let mut r = Router::new();
        // 96 KiB: DMA se não precisa do resultado agora...
        assert_eq!(r.route(96 * 1024, false), Route::Dma);
        // ...mas CPU se precisa (o pedágio é de ida e volta).
        assert_eq!(r.route(96 * 1024, true), Route::Cpu);
        // O dobro exato ainda é o limite.
        assert_eq!(r.route(128 * 1024, true), Route::Cpu);
        assert_eq!(r.route(128 * 1024 + 1, true), Route::Dma);
    }

    #[test]
    fn counters_track_routes() {
        let mut r = Router::new();
        r.route(1, false);
        r.route(1, false);
        r.route(1 << 20, false);
        assert_eq!(r.cpu_ops, 2);
        assert_eq!(r.dma_ops, 1);
    }

    #[test]
    fn boundary_is_inclusive() {
        let mut r = Router::new();
        // Exatamente no limite vai para CPU (<=).
        assert_eq!(r.route(64 * 1024, true), Route::Cpu);
        let mut r2 = Router::new();
        r2.dma_break_even = 4096;
        assert_eq!(r2.route(4096, false), Route::Cpu);
        assert_eq!(r2.route(4097, false), Route::Dma);
    }
}
