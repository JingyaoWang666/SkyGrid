add_library(skygrid_policies builtin_policies.cpp collaborative_policy.cpp policy_catalog.cpp
            actor_encoding.cpp actor_network.cpp)
target_link_libraries(skygrid_policies PUBLIC skygrid_simulation_api)

# Embed the exported actors. No Python interpreter, runtime DLL or working
# directory convention is needed to load a policy on a classroom machine.
set(model_dir "${CMAKE_CURRENT_SOURCE_DIR}/../../assets/models")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${model_dir}/manifest.json")
file(READ "${model_dir}/manifest.json" manifest)
foreach(name IN ITEMS ippo mappo)
  set(actor_file "${model_dir}/${name}.sga")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${actor_file}")
  file(SHA256 "${actor_file}" actual)
  string(JSON expected GET "${manifest}" "${name}" sha256)
  if(NOT actual STREQUAL expected)
    message(FATAL_ERROR "Bad ${name} weights. Restore assets/models or run python -m training.export_actors.")
  endif()
  file(READ "${actor_file}" data HEX)
  string(REGEX REPLACE "(................................)" "\\1\n" data "${data}")
  string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," data "${data}")
  file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/${name}_data.inc"
       CONTENT "@data@" @ONLY)
endforeach()
target_include_directories(skygrid_policies PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
