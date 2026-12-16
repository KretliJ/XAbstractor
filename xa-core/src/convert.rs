//! CONVERT: classificação e filtro das chamadas que cruzam GPU→CPU.
//!
//! As quatro classes (decididas por verificação no VODKA, memória #368–371):
//! - `Convert`: independente + low-arith + dados no canônico + sem overhead
//!   novo + prioridade baixa. Executa síncrono na CPU.
//! - `ConvertAsync`: independente mas o resultado é consumido adiante —
//!   roda em worker de prioridade média/baixa com entrega por fence.
//! - `Conditional`: async viável, mas cria custo novo (ex.: detile) —
//!   só converte quando a CPU está ociosa (sinal do medidor).
//! - `KeepGpu`: caminho crítico ou dependente de co-execução — nunca cruza.
//!
//! O filtro é a função `classify`: três perguntas na ordem
//! (independência → overhead → prioridade), cada uma cortando.

/// Tipos de trabalho que o núcleo trocado pode rotear.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Work {
    /// Compare/hash de peças 64 KiB (o copyback do VODKA): cada peça lê
    /// só o seu range, resultado é bitmap de "difere".
    HashCompare,
    /// Scatter de entries (src_off/dst_off/len): puro memmove por entry.
    Scatter,
    /// Hash "before-twin" das peças antes do submit (pode atrasar 1 frame).
    HashBeforeTwin,
    /// Unswizzle BCn (detile): custo novo na CPU (365 MB/s medidos),
    /// justifica só com CPU ociosa.
    GpuDetile,
    /// Decode de índices/posições para RT build: caminho crítico do
    /// MESMO frame (decode→build→trace).
    RtDecode,
    /// Builds de estrutura RT: incremental, hardware-specific.
    RtBuild,
    /// Draws / DispatchMesh / DispatchRays: razão de ser do silício.
    Render,
    /// Presentation path: ordem absoluta com o present.
    Present,
}

/// A decisão do filtro.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Route {
    /// CPU síncrono, sobre o canônico quente.
    Convert,
    /// CPU em worker de prioridade média/baixa, entrega por fence.
    ConvertAsync,
    /// CPU só se o medidor de ociosidade da CPU disparar.
    Conditional,
    /// Fica na GPU.
    KeepGpu,
}

/// Características de um call-site, preenchidas na classificação manual
/// (o código do call-site declara, o filtro não infere).
#[derive(Debug, Clone, Copy)]
pub struct Site {
    pub work: Work,
    /// A chamada não depende de executar junto de outras (ordencação).
    pub order_independent: bool,
    /// O caminho CPU não custa mais que o GPU nem cria trabalho novo.
    pub no_new_overhead: bool,
    /// Pode rodar em prioridade média/baixa sem atrasar o frame.
    pub low_priority_ok: bool,
    /// O resultado é consumido depois da latência de um worker CPU.
    pub result_deferred: bool,
    /// A CPU está ociosa neste momento (sinal do medidor; ignorado
    /// quando o site não é Conditional).
    pub cpu_idle: bool,
}

/// A função de classificação: as três perguntas na ordem.
pub fn classify(s: &Site) -> Route {
    use Work::*;
    // Pergunta 1: dependência de co-execução derruba qualquer coisa.
    if !s.order_independent {
        return Route::KeepGpu;
    }
    // Trabalhos que o silício de renderiza ou RT existe para fazer.
    match s.work {
        RtBuild | Render | Present => return Route::KeepGpu,
        RtDecode => {
            // Caminho crítico do mesmo frame: prioridade do frame vence.
            return Route::KeepGpu;
        }
        _ => {}
    }
    // Pergunta 2: overhead novo não é conversão, é regressão.
    match s.work {
        GpuDetile => {
            if !s.cpu_idle {
                return Route::KeepGpu;
            }
            // Ociosa: o custo novo cabe — mas ainda é async.
            return Route::Conditional;
        }
        _ => {}
    }
    if !s.no_new_overhead {
        return Route::KeepGpu;
    }
    // Pergunta 3: prioridade baixa/média exige resultado adiado para async.
    if s.low_priority_ok && s.result_deferred {
        Route::ConvertAsync
    } else if s.low_priority_ok {
        Route::Convert
    } else {
        Route::KeepGpu
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn site(work: Work) -> Site {
        Site {
            work,
            order_independent: true,
            no_new_overhead: true,
            low_priority_ok: true,
            result_deferred: true,
            cpu_idle: false,
        }
    }

    #[test]
    fn hash_compare_converts() {
        let mut s = site(Work::HashCompare);
        s.result_deferred = false;
        assert_eq!(classify(&s), Route::Convert);
    }

    #[test]
    fn scatter_converts() {
        let mut s = site(Work::Scatter);
        s.result_deferred = false;
        assert_eq!(classify(&s), Route::Convert);
    }

    #[test]
    fn hash_before_twin_is_async() {
        assert_eq!(classify(&site(Work::HashBeforeTwin)), Route::ConvertAsync);
    }

    #[test]
    fn detile_conditional_only_when_cpu_idle() {
        let mut s = site(Work::GpuDetile);
        s.cpu_idle = false;
        assert_eq!(classify(&s), Route::KeepGpu);
        s.cpu_idle = true;
        assert_eq!(classify(&s), Route::Conditional);
    }

    #[test]
    fn rt_decode_never_crosses_critical_path() {
        // Filtro final derrubou o RT decode: caminho crítico mesmo frame.
        assert_eq!(classify(&site(Work::RtDecode)), Route::KeepGpu);
    }

    #[test]
    fn co_execution_dependency_kills_everything() {
        let mut s = site(Work::HashCompare);
        s.order_independent = false;
        assert_eq!(classify(&s), Route::KeepGpu);
    }

    #[test]
    fn new_overhead_kills_conversion() {
        let mut s = site(Work::HashCompare);
        s.no_new_overhead = false;
        assert_eq!(classify(&s), Route::KeepGpu);
    }

    #[test]
    fn high_priority_kills_conversion() {
        let mut s = site(Work::HashCompare);
        s.low_priority_ok = false;
        assert_eq!(classify(&s), Route::KeepGpu);
    }

    #[test]
    fn render_rt_present_always_gpu() {
        for w in [Work::RtBuild, Work::Render, Work::Present] {
            assert_eq!(classify(&site(w)), Route::KeepGpu, "{w:?}");
        }
    }

    #[test]
    fn deferred_but_not_low_priority_stays_gpu() {
        // Async viável mas o site precisa do resultado em alta prioridade.
        let mut s = site(Work::HashCompare);
        s.low_priority_ok = false;
        s.result_deferred = true;
        assert_eq!(classify(&s), Route::KeepGpu);
    }
}
