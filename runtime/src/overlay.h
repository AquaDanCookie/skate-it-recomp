#pragma once
#include <SDL3/SDL.h>

struct VkCommandBuffer_T;

// In-game settings menu (Esc / controller chord), drawn with Dear ImGui over
// the presented frame.
namespace overlay {

// Drawn with Vulkan into pictures of `format` (a VkFormat), with up to `frames`
// of them under way on the GPU.
void init(SDL_Window* window, int format, int frames);
void set_format(int format);
// The setup window of the released program, which SDL draws.
void init_setup(SDL_Window* window, SDL_Renderer* renderer);
void shutdown();
// Returns true if the event was consumed by the menu.
bool process_event(const SDL_Event& e);
bool is_open();
bool is_visible();  // the menu or the start-up hint is on screen
void window_changed();  // the window settings were changed
void pump();  // main thread: apply window changes made in the menu
void toggle();
// Draws the menu (if open) into the open render pass.
void render(VkCommandBuffer_T* commands);

}  // namespace overlay
