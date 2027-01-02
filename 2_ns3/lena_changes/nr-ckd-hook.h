#ifndef NR_CKD_HOOK_H
#define NR_CKD_HOOK_H
#include <ns3/spectrum-value.h>
#include <cstdint>
#include <functional>
namespace ns3
{
/** Hooks for external DL MCS controllers (CausalKD study). Empty functions leave 5G-LENA unchanged. */
struct NrCkdHook
{
    static inline double traceStep = 0; //!< s; >0: trace angles are in radians and Doppler runs from the start of each trace step
    static inline bool harqSameResources = false; //!< a DL retransmission takes the symbols of the first attempt, not the rest of the slot
    static inline uint16_t rntiStep = 0; //!< >0: cell k numbers its users from k * rntiStep, so that the hooks can tell cells apart
    static inline uint16_t rntiNext = 0;
    static uint16_t RntiBase() { uint16_t b = rntiNext; rntiNext += rntiStep; return b; }
    static inline std::function<uint8_t(uint16_t, uint8_t, uint8_t)> select;                 //!< rnti, wbCqi, LENA MCS -> MCS
    static inline std::function<void(uint16_t, uint8_t, uint8_t, uint8_t, uint32_t)> dci;    //!< rnti, harqId, mcs, symbols, TB bytes (new data)
    static inline std::function<void(uint16_t, uint8_t, uint8_t, bool, bool)> harq;          //!< rnti, harqId, rv, ok, last attempt
    static inline std::function<void(uint16_t, uint8_t)> cqi;                                //!< rnti, wbCqi received at the scheduler
    static inline std::function<void(uint16_t, const SpectrumValue&)> sinr;                  //!< rnti, SINR of a DL data reception
};
} // namespace ns3
#endif
