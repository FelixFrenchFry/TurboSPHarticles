find_package(GTest CONFIG REQUIRED)

# keep the maintained suite explicit
add_executable(TSP_Tests
    "unit/boundary_mesh_placement.cpp"
    "unit/cell_frame.cpp"
    "unit/checkpoint.cpp"
    "unit/distributed_backend_gpu.cpp"
    "unit/mesh_carving.cpp"
    "unit/mesh_sampling_split.cpp"
    "unit/neighbor_lists.cpp"
    "unit/neighbor_search.cpp"
    "unit/rigid_body_properties.cpp"
    "unit/rigid_solver.cpp"
    "unit/scratch_storage.cpp"
    "unit/snapshot_format.cpp"
    "unit/sph_density.cpp"
    "unit/sph_integration.cpp"
    "unit/sph_kernels.cpp"
    "unit/sph_non_pressure.cpp"
    "unit/sph_pressure.cpp"
    "unit/state_serialization.cpp"
    "unit/triangle_surface.cpp"
)
target_link_libraries(TSP_Tests PRIVATE TSP_H GTest::gtest_main)

if(ENABLE_CUDA)
    set_target_properties(TSP_Tests PROPERTIES
        CUDA_RESOLVE_DEVICE_SYMBOLS ON
        INTERPROCEDURAL_OPTIMIZATION OFF
    )
endif()

include(GoogleTest)
gtest_discover_tests(TSP_Tests
    DISCOVERY_MODE PRE_TEST
    PROPERTIES LABELS unit TIMEOUT 30
)

if(ENABLE_MPI AND MPIEXEC_EXECUTABLE)
    add_executable(TSP_MPI_Tests
        "integration/domain_decomp_lookup_gpu.cpp"
        "integration/fluid_halo_exchange.cpp"
        "integration/orb_cut_feedback.cpp"
        "integration/orb_node_alignment.cpp"
        "integration/orb_memory_limit.cpp"
    )
    target_link_libraries(TSP_MPI_Tests PRIVATE TSP_D GTest::gtest)

    if(ENABLE_CUDA)
        set_target_properties(TSP_MPI_Tests PROPERTIES
            CUDA_RESOLVE_DEVICE_SYMBOLS ON
            INTERPROCEDURAL_OPTIMIZATION OFF
        )
    endif()

    add_test(NAME FluidHaloExchangeMPI COMMAND
        ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 3 ${MPIEXEC_PREFLAGS}
        $<TARGET_FILE:TSP_MPI_Tests> ${MPIEXEC_POSTFLAGS}
    )
    set_tests_properties(FluidHaloExchangeMPI PROPERTIES LABELS mpi PROCESSORS 3 TIMEOUT 45)
endif()
