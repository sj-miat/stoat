# Makefile for the Dlib convergence experiment
#
# Location: experiments/dlib_convergence/
#
# Targets:
#   all            - build the C++ program (default)
#   run            - build (if needed) and run the C++ experiment, writing the CSV
#   analyze        - build the CSV if needed, then run the R analysis script
#   clean          - remove the built binary, generated CSV, .err log and output dir
#   clean-all      - same as clean
#
# Variables (override on the command line, e.g. make CXX=clang++):
#   ROOT      : repository root (default: two levels up from this Makefile)
#   CXX       : C++ compiler (default: clang++)
#   CXXFLAGS  : extra compiler flags
#   CSV       : output CSV path (default: dlib_convergence.csv)
#   RSCRIPT   : Rscript executable (default: Rscript)

ROOT      ?= ../..
CXX       ?= clang++
CXXFLAGS  ?= -std=c++17 -O2 -DSTOAT_VERSION=\"v0.0.4\" -Wall -Wextra
CSV       ?= dlib_convergence.csv
RSCRIPT   ?= Rscript

# Include paths needed by the sources.
INCLUDES  := -I$(ROOT)/deps/eigen \
             -I$(ROOT)/deps/dlib/dlib/.. \
             -isystem /opt/homebrew/include


# Sources (relative to repository root).
CPP_SRC   := $(ROOT)/experiments/dlib_convergence/dlib_convergence_plan.cpp \
             $(ROOT)/src/anova_svd.cpp \
             $(ROOT)/src/stat_utils.cpp \
             $(ROOT)/src/log.cpp

BIN       := dlib_convergence_plan
R_SCRIPT  := dlib_convergence_analysis.R
OUT_DIR   := dlib_convergence_out

.PHONY: all run analyze clean clean-all

all: $(BIN)

$(BIN): $(CPP_SRC) $(ROOT)/src/anova_svd.hpp $(ROOT)/src/stat_utils.hpp $(ROOT)/src/log.hpp
	$(CXX) $(CXXFLAGS) $(INCLUDES) $(ARCHFLAGS) $(CPP_SRC) -o $@

run: $(CSV)

$(CSV): $(BIN)
	./$(BIN) > $(CSV)
	@echo "CSV written to $(CSV)"

analyze: $(CSV)
	$(RSCRIPT) $(R_SCRIPT) $(CSV) $(OUT_DIR)

clean:
	rm -f $(BIN) $(CSV) dlib_convergence.err
	rm -rf $(OUT_DIR)

clean-all: clean
