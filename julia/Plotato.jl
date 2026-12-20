# Backward-compatible entrypoint; canonical Julia package lives in julia/src/Plotato.jl
include(joinpath(@__DIR__, "src", "Plotato.jl"))
