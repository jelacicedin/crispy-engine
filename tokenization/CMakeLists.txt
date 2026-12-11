add_library(crispy_tokenization)
target_sources(crispy_tokenization PUBLIC FILE_SET CXX_MODULES FILES tokenizer.cpp encoder.cpp)
target_compile_options(crispy_tokenization PRIVATE -Wall -Wextra)