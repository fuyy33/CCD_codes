
infile = ARGS[1]
single_area = parse(Float64, ARGS[2])
maize_area = parse(Float64, ARGS[3])
proj = ARGS[4]
outpath = ARGS[5]

include("/gtiffio.jl")
include("/recognize_core.jl")

dist, ref = readgtiff(infile)

##
tot_area = single_area + maize_area
dist_tot = sum(dist, dims=3)[:, :, 1]
threshold1, tot = recognize(dist_tot, ref, 10000tot_area; proj=proj, rev=true) 

dist1 = dist[:, :, 1] ./ dist_tot
dist1[.!tot] .= 0
threshold2, single = recognize(dist1, ref, 10000single_area; proj=proj, rev=true) 

classified = UInt8(6) * UInt8.(tot).- UInt8(5) * single # maize 6, Srice 1
println("$outpath $threshold1 $threshold2")
writegtiff(outpath, classified, ref; nthread=40)
